//! `spark generate|chat|serve` for Muse Glimmer. A reply is a list of messages, each `<|start|>assistant to=R`,
//! `<|message|>`, the body and `<|eom|>`; the last one ends with `<|eot|>`. R is `self` for the reasoning, `user` for
//! the answer, else the tool that is called. The prompt ends after `<|start|>assistant`: the model picks R itself.
use super::forward::MuseModel;
use crate::{
    chat::{Hold, Json, Msg},
    gguf::Gguf,
    ops::Sampler,
    tokenizer::Tokenizer,
};
use anyhow::{Context, bail, ensure};
use std::collections::VecDeque;
use std::io::{BufRead, Write};

const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
/// Ends a message that another one of the same turn follows.
const EOM: &str = "<|eom|>";
/// Ends the turn.
const EOT: &str = "<|eot|>";
/// Appended to a prompt whose reply is the answer alone.
const TO_USER: &str = " to=user<|message|>";

pub use crate::gemma4::gpu_defaults;

/// Runtime options of `generate`, `chat` and `serve`.
#[derive(Clone, Debug)]
pub struct MuseOpts {
    pub sampler: Sampler,
    /// Reasoning tokens before the answer is forced; 0: no limit.
    pub thinking_budget: usize,
    pub think_default: bool,
}

/// The `Reasoning strength` of the system prompt, which the model knows as low, medium, high and xhigh. High is
/// the template's default. The model has no level without reasoning: "none" asks for the lowest one.
pub fn parse_strength(effort: Option<&str>, think: bool) -> anyhow::Result<&'static str> {
    Ok(match effort.map(str::trim).filter(|s| !s.is_empty()) {
        None if think => "high",
        None | Some("none" | "minimal" | "low") => "low",
        Some("medium") => "medium",
        Some("high") => "high",
        Some("xhigh" | "max") => "xhigh",
        Some(e) => {
            bail!("unknown reasoning_effort '{e}' (none, minimal, low, medium, high, xhigh or max)")
        }
    })
}

fn tool_defs(tools: &[Json]) -> String {
    let quote = |s: &str| Json::Str(s.into()).dump();
    let mut s = String::from(
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
         You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
         <atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n\
         <atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n\
         </atem:function_calls>\n\n\
         String and scalar parameters should be specified as is, while lists and objects should use JSON format. \
         Note that spaces for string values are not stripped. The output is not expected to be valid XML and is \
         parsed with regular expressions.\n\
         Here are the functions available in JSONSchema format:\n// Tool metadata\n",
    );
    for ns in namespaces(tools) {
        s += &format!("{{\"name\": {}, \"description\": \"\"}}\n", quote(ns));
    }
    s += "// Function schemas";
    for f in tools.iter().map(|t| t.get("function")) {
        s += &format!(
            "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
            f.get("name").dump(),
            f.get("description").dump(),
            f.get("parameters").dump()
        );
    }
    s + "\n\nHere's an example of how to call a function in the tool set:\n\
         (If the tool namespace is not specified, invoke the function directly as `example_function_name` rather \
         than `example_tool_name.example_function_name`)\n\n\
         to=example_tool_name.example_function_name\n\n\
         <atem:function_calls>\n<atem:invoke name=\"example_tool_name.example_function_name\">\n\
         <atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n\
         <atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\
         \"multiple\" lines\n</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
}

/// The part of each tool name before its first dot, once each.
fn namespaces(tools: &[Json]) -> Vec<&str> {
    let mut seen = vec![];
    for t in tools {
        let name = t.get("function").get("name").as_str().unwrap_or("");
        let ns = name.split('.').next().unwrap_or("");
        if !seen.contains(&ns) {
            seen.push(ns);
        }
    }
    seen
}

/// The file's chat template, without its BOS token (`encode_special` adds it) and its optional date line.
pub fn render(msgs: &[Msg], tools: &[Json], strength: &str) -> String {
    let system = |text: &str, own_strength: bool| {
        let mut s = format!("{START}system{MESSAGE}{text}\n\n");
        if !own_strength {
            s += &format!("Reasoning strength: {strength}.\n\n");
        }
        if !tools.is_empty() {
            s += &tool_defs(tools);
            s += "\n\n";
        }
        s += "# Valid recipients: \"self\"";
        for ns in namespaces(tools) {
            s += &format!(", \"{ns}.*\"");
        }
        s + ", \"user\"." + EOT
    };
    let mut s = String::new();
    if !msgs.iter().any(|m| m.role == "system") {
        s += &system(
            "You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.",
            false,
        );
    }
    // The tools the last calls named: their results come back in the same order.
    let mut called: VecDeque<&str> = VecDeque::new();
    for (i, m) in msgs.iter().enumerate() {
        match m.role.as_str() {
            "system" => {
                let text = m
                    .content
                    .replace("Reasoning effort", "Reasoning strength")
                    .replace("Reasoning Effort", "Reasoning Strength")
                    .replace("reasoning effort", "reasoning strength")
                    .replace("REASONING EFFORT", "REASONING STRENGTH");
                let own = text.to_lowercase().contains("reasoning strength");
                s += &system(&text, own);
            }
            "user" => s += &format!("{START}user{MESSAGE}{}{EOT}", m.content),
            "tool" => {
                let name = called.pop_front().unwrap_or("");
                s += &format!(
                    "{START}tool {name}{MESSAGE}<tool_output name=\"{name}\">\n{}\n</tool_output>{EOT}",
                    m.content
                );
            }
            "assistant" => {
                if let Some(r) = m.reasoning.as_deref().filter(|r| !r.is_empty()) {
                    s += &format!("{START}assistant to=self{MESSAGE}{r}{EOM}");
                }
                called = m.calls.iter().map(|c| c.name.as_str()).collect();
                if m.calls.is_empty() {
                    s += &format!("{START}assistant{TO_USER}{}{EOT}", m.content);
                }
                let more = msgs.get(i + 1).is_some_and(|n| n.role == "assistant");
                for (k, c) in m.calls.iter().enumerate() {
                    s += &format!(
                        "{START}assistant to={0}{MESSAGE}<atem:function_calls>\n<atem:invoke name=\"{0}\">\n",
                        c.name
                    );
                    if let Json::Obj(args) = &c.args {
                        for (k, v) in args {
                            let v = v.as_str().map_or_else(|| v.dump(), str::to_string);
                            s += &format!("<atem:parameter name=\"{k}\">{v}</atem:parameter>\n");
                        }
                    }
                    s += "</atem:invoke>\n</atem:function_calls>";
                    s += if k + 1 < m.calls.len() || more {
                        EOM
                    } else {
                        EOT
                    };
                }
            }
            _ => {}
        }
    }
    s + START + "assistant"
}

/// The calls of one message to a tool: (name, arguments as JSON). A parameter that the tool's schema calls a string
/// stays as written; any other is read as JSON when it is that.
pub fn parse_calls(body: &str, tools: &[Json]) -> Vec<(String, String)> {
    let mut calls = vec![];
    for block in body.split("<atem:invoke name=\"").skip(1) {
        let Some((name, rest)) = block.split_once("\">") else {
            continue;
        };
        // A reply cut off inside a call is not a call.
        let Some((params, _)) = rest.split_once("</atem:invoke>") else {
            continue;
        };
        let schema = tools
            .iter()
            .map(|t| t.get("function"))
            .find(|f| f.get("name").as_str() == Some(name))
            .map(|f| f.get("parameters").get("properties"));
        let mut args = serde_json::Map::new();
        for p in params.split("<atem:parameter name=\"").skip(1) {
            let Some((key, v)) = p.split_once("\">") else {
                continue;
            };
            let v = v.split("</atem:parameter>").next().unwrap_or(v);
            let string = schema.is_some_and(|s| s.get(key).get("type").as_str() == Some("string"));
            let v = (!string)
                .then(|| serde_json::from_str(v.trim()).ok())
                .flatten()
                .unwrap_or_else(|| v.into());
            args.insert(key.into(), v);
        }
        calls.push((name.into(), serde_json::Value::Object(args).to_string()));
    }
    calls
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part {
    Think,
    Text,
    Call,
}

/// Splits the reply's tokens into the bodies of its messages.
struct Channels {
    start: Option<u32>,
    message: Option<u32>,
    ends: [Option<u32>; 2],
    /// `None` between the messages and in their headers.
    part: Option<Part>,
    /// Tokens whose text is not complete yet: of the header, or the tail of a body.
    buf: Vec<u32>,
    /// Nothing of the current body came out yet.
    fresh: bool,
}

impl Channels {
    /// `part`: where the reply starts, `None` for inside a header.
    fn new(tok: &Tokenizer, part: Option<Part>) -> Self {
        Channels {
            start: tok.token_id(START),
            message: tok.token_id(MESSAGE),
            ends: [tok.token_id(EOM), tok.token_id(EOT)],
            part,
            buf: vec![],
            fresh: true,
        }
    }

    fn enter(&mut self, part: Option<Part>) {
        self.part = part;
        self.buf.clear();
        self.fresh = true;
    }

    /// The text that `t` completes: its message's kind, whether it is the first of that message, the text.
    fn push(&mut self, tok: &Tokenizer, t: u32) -> Option<(Part, bool, String)> {
        let id = Some(t);
        if id == self.start || self.ends.contains(&id) {
            self.enter(None);
            return None;
        }
        if id == self.message {
            let header = tok.decode(&self.buf).unwrap_or_default();
            let to = header
                .split_once("to=")
                .and_then(|h| h.1.split_whitespace().next());
            self.enter(Some(match to {
                Some("self") => Part::Think,
                Some("user") | None => Part::Text,
                Some(_) => Part::Call,
            }));
            return None;
        }
        self.buf.push(t);
        let part = self.part?;
        let s = tok.decode(&self.buf).unwrap_or_default();
        if s.is_empty() || s.ends_with('\u{FFFD}') {
            return None;
        }
        self.buf.clear();
        Some((part, std::mem::take(&mut self.fresh), s))
    }
}

struct Limits<'a> {
    tokens: usize,
    /// Reasoning tokens; 0: no limit.
    thinking: usize,
    stops: &'a [String],
}

/// Decodes a reply that starts in `part` and hands its text to `piece` (see `Channels::push`), which returns false to
/// stop. Returns the number of tokens and whether the reply ended by itself or on a stop string.
fn decode(
    m: &mut MuseModel,
    tok: &Tokenizer,
    mut logits: Vec<f32>,
    smp: &mut Sampler,
    lim: Limits,
    part: Option<Part>,
    mut piece: impl FnMut(Part, bool, &str) -> bool,
) -> anyhow::Result<(usize, bool)> {
    let eom = tok.token_id(EOM);
    // `<|eom|>` ends a message, not the turn. A grammar covers the one message of its reply, so there it does both.
    let one_message = smp.limit.as_ref().is_some_and(|l| l.has_grammar());
    let eos: Vec<u32> = tok
        .eos_ids()
        .into_iter()
        .filter(|&t| one_message || Some(t) != eom)
        .collect();
    let to_answer = tok.encode(&format!("{EOM}{START}assistant{TO_USER}"))?;
    let mut ch = Channels::new(tok, part);
    let mut hold = Hold::new(false, lim.stops.to_vec());
    let (mut n, mut thought, mut ended) = (0, 0, false);
    while n < lim.tokens {
        let next = smp.pick(&logits)? as u32;
        if eos.contains(&next) {
            ended = true;
            break;
        }
        n += 1;
        crate::term::decoded(1);
        if let Some((p, first, s)) = ch.push(tok, next) {
            let go = if p == Part::Text {
                let s = hold.push(&s);
                s.is_empty() || piece(p, first, s)
            } else {
                piece(p, first, &s)
            };
            if hold.stopped {
                ended = true;
                break;
            }
            if !go {
                break;
            }
        }
        if n == lim.tokens {
            break;
        }
        thought += usize::from(ch.part == Some(Part::Think));
        logits = if lim.thinking > 0
            && thought >= lim.thinking
            && ch.part == Some(Part::Think)
            && m.toks.len() + to_answer.len() + 1 < m.cfg.n_ctx
        {
            ch.enter(Some(Part::Text));
            m.prefill(&[&[next], &to_answer[..]].concat())
        } else {
            m.step(next)
        };
        // The forced header takes context too.
        if m.toks.len() >= m.cfg.n_ctx {
            break;
        }
    }
    if !hold.stopped && !hold.rest().is_empty() {
        piece(Part::Text, false, hold.rest());
    }
    Ok((n, ended))
}

/// `spark generate`: the prompt as it is, no template.
pub fn generate(g: &Gguf, prompt: &str, n: usize, opts: MuseOpts) -> anyhow::Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = MuseModel::new(g)?;
    let ids = tok.encode_special(prompt, true)?;
    let max_ctx = m.cfg.n_ctx;
    ensure!(
        !ids.is_empty() && ids.len() < max_ctx,
        "{}",
        crate::serve::too_long(ids.len(), max_ctx)
    );
    let logits = m.prefill(&ids);
    let mut smp = opts.sampler;
    let lim = Limits {
        tokens: n.min(max_ctx - ids.len()),
        thinking: 0,
        stops: &[],
    };
    // A templated prompt ends inside a header, any other one in plain text.
    let part = (!prompt.ends_with(&format!("{START}assistant"))).then_some(Part::Text);
    decode(&mut m, &tok, logits, &mut smp, lim, part, |_, _, s| {
        print!("{s}");
        std::io::stdout().flush().is_ok()
    })?;
    println!();
    Ok(())
}

pub fn chat(g: &Gguf, system: Option<String>, n: usize, opts: MuseOpts) -> anyhow::Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = MuseModel::new(g)?;
    let max_ctx = m.cfg.n_ctx;
    let strength = parse_strength(None, opts.think_default)?;
    let stdin = std::io::stdin();
    loop {
        print!("{}", crate::term::prompt());
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim_end();
        if line.is_empty() {
            continue;
        }
        // The cache holds the last reply up to its end token.
        let first = m.toks.is_empty();
        let mut text = if first {
            let msgs: Vec<Msg> = system
                .iter()
                .map(|s| Msg::new("system", s))
                .chain([Msg::new("user", line)])
                .collect();
            render(&msgs, &[], strength)
        } else {
            format!("{EOT}{START}user{MESSAGE}{line}{EOT}{START}assistant")
        };
        if !opts.think_default {
            text += TO_USER;
        }
        let ids = tok.encode_special(&text, first)?;
        if m.toks.len() + ids.len() >= max_ctx {
            println!("context is full ({max_ctx} tokens); restart the chat");
            break;
        }
        let logits = m.prefill(&ids);
        let lim = Limits {
            tokens: n.min(max_ctx - m.toks.len()),
            thinking: opts.thinking_budget,
            stops: &[],
        };
        let part = (!opts.think_default).then_some(Part::Text);
        let (dim, plain) = if crate::term::out() {
            ("\x1b[2m", "\x1b[0m")
        } else {
            ("", "")
        };
        let mut last = Part::Text;
        let mut smp = opts.sampler.clone();
        decode(&mut m, &tok, logits, &mut smp, lim, part, |p, _, s| {
            if p != last {
                print!(
                    "{}",
                    match (last, p) {
                        (_, Part::Think) => dim.to_string(),
                        (Part::Think, _) => format!("{plain}\n"),
                        _ => "\n".to_string(),
                    }
                );
                last = p;
            }
            print!("{s}");
            std::io::stdout().flush().is_ok()
        })?;
        println!("{}", if last == Part::Think { plain } else { "" });
    }
    Ok(())
}

/// The chat of `spark serve` (see `serve::Own`): one request at a time, JSON or SSE. Reasoning arrives as
/// `reasoning_content`. A prompt that leaves the cached tokens goes on from the last one they share.
pub fn serve<'a>(
    g: &'a Gguf,
    tok: &'a Tokenizer,
    name: &'a str,
    opts: MuseOpts,
) -> anyhow::Result<crate::serve::Own<'a>> {
    use serde_json::json;
    gpu_defaults();
    let mut m = MuseModel::new(g)?;
    crate::serve::warm_up(tok, |ids| {
        m.prefill(ids);
        m.reset();
    })?;
    let max_ctx = m.cfg.n_ctx;
    Ok(Box::new(
        move |c: &mut std::net::TcpStream,
              q: &crate::serve::ChatRequest,
              trace: Option<&crate::request_log::Trace>| {
            ensure!(
                q.messages.iter().all(|m| m.images.is_empty()),
                "{} models take no images yet",
                super::ARCH
            );
            let think = q.think.unwrap_or(opts.think_default);
            let strength = parse_strength(q.reasoning_effort.as_deref(), think)?;
            let mut text = render(&q.messages, &q.tools, strength);
            // Without reasoning the reply is the answer, unless it may be a call. A grammar is for the answer, and
            // refuses the header's tokens.
            let answer = q.grammar.is_some() || (!think && q.tools.is_empty());
            if answer {
                text += TO_USER;
            }
            let ids = tok
                .encode_special(&text, true)
                .context("cannot encode prompt")?;
            ensure!(
                ids.len() < max_ctx,
                "{}",
                crate::serve::too_long(ids.len(), max_ctx)
            );
            let mut smp = opts.sampler.clone();
            macro_rules! take { ($($q:ident => $s:ident),*) => { $(if let Some(v) = q.$q { smp.$s = v; })* } }
            take!(
                temperature => temp, top_k => top_k, top_p => top_p, min_p => min_p,
                presence_penalty => presence, frequency_penalty => frequency, repeat_penalty => repeat,
                penalty_last_n => last_n, dry_multiplier => dry_mult, dry_base => dry_base,
                dry_allowed_length => dry_allowed
            );
            if let Some(s) = q.seed {
                smp.rng = s.max(1);
            }
            smp.limit = crate::grammar::Constraint::new(q, tok)?;

            let t = std::time::Instant::now();
            if q.stream && !q.head_sent {
                let _ = write!(c, "{}", crate::serve::sse_head(c));
            }
            let keep = m.reuse(&ids);
            let logits = crate::serve::alive(c, q.stream, || m.prefill(&ids[keep..]));
            let prefill_s = t.elapsed().as_secs_f64();
            if let Some(trace) = trace {
                trace.generating();
            }
            let chunk = |d: serde_json::Value, fin: Option<&str>| json!({"object": "chat.completion.chunk", "model": name, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]});
            let tools = q.tool_calls && !q.tools.is_empty();
            let (mut content, mut reasoning, mut bodies) =
                (String::new(), String::new(), Vec::<String>::new());
            let mut alive = std::time::Instant::now();
            let lim = Limits {
                tokens: q.max_tokens.unwrap_or(usize::MAX).min(max_ctx - ids.len()),
                thinking: q.thinking_budget.unwrap_or(opts.thinking_budget),
                stops: &q.stop,
            };
            let part = answer.then_some(Part::Text);
            let (count, ended) =
                decode(&mut m, tok, logits, &mut smp, lim, part, |p, first, s| {
                    let key = match p {
                        Part::Call if tools => {
                            if first {
                                bodies.push(String::new());
                            }
                            bodies.last_mut().unwrap().push_str(s);
                            return !q.stream || crate::serve::held(c, &mut alive);
                        }
                        Part::Think => {
                            reasoning += s;
                            if let Some(trace) = trace {
                                trace.parts(s, "");
                            }
                            "reasoning_content"
                        }
                        _ => {
                            content += s;
                            if let Some(trace) = trace {
                                trace.parts("", s);
                            }
                            "content"
                        }
                    };
                    !q.stream || write!(c, "data: {}\n\n", chunk(json!({key: s}), None)).is_ok()
                })?;
            let calls: Vec<_> = bodies
                .iter()
                .flat_map(|b| parse_calls(b, &q.tools))
                .enumerate()
                .map(|(k, (f, a))| {
                    let mut c = json!({"id": format!("call_{k}"), "type": "function", "function": {"name": f, "arguments": a}});
                    if q.stream {
                        c["index"] = k.into();
                    }
                    c
                })
                .collect();
            let finish = if !calls.is_empty() {
                "tool_calls"
            } else if ended {
                "stop"
            } else {
                "length"
            };
            if let Some(trace) = trace {
                let tools = if calls.is_empty() {
                    String::new()
                } else {
                    serde_json::to_string(&calls).unwrap_or_default()
                };
                trace.output(&reasoning, &content, &tools);
            }
            let d = crate::serve::Done {
                prompt: ids.len(),
                cached: keep,
                completion: count,
                prefill_s,
                finish,
            };
            let timings = d.timings(t);
            let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": count, "total_tokens": ids.len() + count, "prompt_tokens_details": {"cached_tokens": keep}});
            if q.stream {
                if !calls.is_empty() {
                    let _ = write!(c, "data: {}\n\n", chunk(json!({"tool_calls": calls}), None));
                }
                let mut last = chunk(json!({}), Some(finish));
                last["usage"] = usage.clone();
                last["timings"] = timings;
                let _ = write!(c, "data: {last}\n\n");
                if q.include_usage {
                    let _ = write!(
                        c,
                        "data: {}\n\n",
                        json!({"object": "chat.completion.chunk", "model": name, "choices": [], "usage": usage})
                    );
                }
                let _ = write!(c, "data: [DONE]\n\n");
            } else {
                let mut message = json!({"role": "assistant", "content": content});
                if !reasoning.is_empty() {
                    message["reasoning_content"] = reasoning.into();
                }
                if !calls.is_empty() {
                    message["tool_calls"] = calls.into();
                }
                let b = json!({"object": "chat.completion", "model": name, "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage, "timings": timings});
                crate::serve::send(c, "200 OK", "application/json", &b.to_string());
            }
            Ok(d)
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{Call, tool_def};

    fn weather() -> Json {
        tool_def(
            &serde_json::from_str(
                r#"{"type":"function","function":{"name":"web.get","description":"Get \"it\"","parameters":{"type":"object","properties":{"id":{"type":"string"},"n":{"type":"integer"}}}}}"#,
            )
            .unwrap(),
        )
        .unwrap()
    }

    /// The expected texts are the output of the file's Jinja template (tests/fixtures/muse_template.json).
    #[test]
    fn render_matches_the_template() {
        let want: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/muse_template.json")).unwrap();
        let plain = [Msg::new("user", "hi")];
        assert_eq!(render(&plain, &[], "high"), want["plain"]);
        let mut call = Msg::new("assistant", "");
        call.reasoning = Some("plan".into());
        call.calls = ["1", "2"]
            .map(|id| Call {
                name: "web.get".into(),
                args: serde_json::from_str(&format!(
                    r#"{{"id":"{id}","n":3,"deep":{{"a":[1,true]}},"none":null}}"#
                ))
                .unwrap(),
            })
            .to_vec();
        let mut done = Msg::new("assistant", "ok");
        done.reasoning = Some("easy".into());
        let turns = [
            Msg::new("system", "Be brief.\nReasoning effort: low"),
            Msg::new("user", "go"),
            call,
            Msg::new("tool", "A"),
            Msg::new("tool", "B"),
            done,
            Msg::new("user", "more"),
        ];
        assert_eq!(render(&turns, &[weather()], "high"), want["tools"]);
        let system = [Msg::new("system", "Be brief."), Msg::new("user", "go")];
        assert_eq!(render(&system, &[], "xhigh"), want["system"]);
    }

    #[test]
    fn calls_follow_the_schema() {
        let body = "<atem:function_calls>\n<atem:invoke name=\"web.get\">\n\
                    <atem:parameter name=\"id\">42</atem:parameter>\n<atem:parameter name=\"n\">3</atem:parameter>\n\
                    </atem:invoke>\n<atem:invoke name=\"other\">\n<atem:parameter name=\"x\"> a b</atem:parameter>\n\
                    </atem:invoke>\n<atem:invoke name=\"cut\">\n<atem:parameter name=\"x\">1";
        assert_eq!(
            parse_calls(body, &[weather()]),
            [
                ("web.get".to_string(), r#"{"id":"42","n":3}"#.to_string()),
                ("other".to_string(), r#"{"x":" a b"}"#.to_string()),
            ]
        );
    }

    #[test]
    fn strength_levels() {
        assert_eq!(parse_strength(None, true).unwrap(), "high");
        assert_eq!(parse_strength(None, false).unwrap(), "low");
        assert_eq!(parse_strength(Some("none"), false).unwrap(), "low");
        assert_eq!(parse_strength(Some("max"), true).unwrap(), "xhigh");
        assert!(parse_strength(Some("0.4"), true).is_err());
    }

    /// A tokenizer of single bytes and the marker tokens.
    fn tokenizer() -> Tokenizer {
        use crate::gguf::Value;
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.resize(32, 0);
        let path = std::env::temp_dir().join(format!("spark-{}-muse-tok.gguf", std::process::id()));
        std::fs::write(&path, file).unwrap();
        let mut g = Gguf::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let mut vocab: Vec<String> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
            .into_iter()
            .map(String::from)
            .collect();
        vocab.sort();
        let plain = vocab.len();
        vocab.extend([START, MESSAGE, EOM, EOT].map(String::from));
        let types = (0..vocab.len()).map(|i| Value::U32(if i < plain { 1 } else { 3 }));
        for (k, v) in [
            ("model", Value::Str("gpt2".into())),
            ("pre", Value::Str("llama4".into())),
            ("token_type", Value::Arr(types.collect())),
            (
                "tokens",
                Value::Arr(vocab.into_iter().map(Value::Str).collect()),
            ),
            ("merges", Value::Arr(vec![])),
        ] {
            g.meta.insert(format!("tokenizer.ggml.{k}"), v);
        }
        Tokenizer::from_gguf(&g).unwrap()
    }

    #[test]
    fn a_reply_splits_into_its_messages() {
        let tok = tokenizer();
        let split = |part, text: &str| {
            let mut ch = Channels::new(&tok, part);
            let mut out: Vec<(Part, String)> = vec![];
            for t in tok.encode(text).unwrap() {
                if let Some((p, first, s)) = ch.push(&tok, t) {
                    if first {
                        out.push((p, String::new()));
                    }
                    out.last_mut().unwrap().1 += &s;
                }
            }
            out
        };
        let reply = " to=self<|message|>plan \u{4f60}<|eom|><|start|>assistant to=web.get<|message|>A<|eom|>\
                     <|start|>assistant to=web.get<|message|>B<|eom|><|start|>assistant to=user<|message|>ok \u{1f680}";
        assert_eq!(
            split(None, reply),
            [
                (Part::Think, "plan \u{4f60}".to_string()),
                (Part::Call, "A".to_string()),
                (Part::Call, "B".to_string()),
                (Part::Text, "ok \u{1f680}".to_string()),
            ]
        );
        // A prompt that ends with the header of the answer.
        assert_eq!(
            split(Some(Part::Text), "hi"),
            [(Part::Text, "hi".to_string())]
        );
    }
}
