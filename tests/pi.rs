//! `spark pi` with a real `spark serve` and a fake docker: a script that logs what it is asked to do and, as the
//! container, calls the server the way pi would. It needs a POSIX shell and curl.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Child, Command, Output, Stdio};

/// `run` reads the server from pi's models.json and asks it over the address a container would use.
const FAKE_DOCKER: &str = r#"#!/bin/sh
printf '%s\n' "$*" >> "$FAKE_LOG"
case "$1" in
  version) echo 27.0.0 ;;
  image) exit 0 ;;
  network) echo ;;
  run)
    models=$PIBOX_DATA_DIR/home/.pi/agent/models.json
    host=$(sed -n 's|.*"baseUrl": "http://\(.*\)/v1".*|\1|p' "$models")
    url=http://127.0.0.1:${host#*:}
    ask() { p=$1; shift; curl -s -m 60 -o "$FAKE_LOG.body" -w '%{http_code}' -H "Host: $host" \
      -H "Authorization: Bearer $SPARK_API_KEY" "$@" "$url$p"; }
    echo "host=$host"
    [ -z "$FAKE_RUN" ] || . "$FAKE_RUN"
    echo "chat=$(ask /v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}')"
    echo "stats=$(ask /api/stats) mcp=$(ask /api/mcp)"
    exit 7 ;;
esac
"#;

struct Env {
    root: PathBuf,
}

impl Env {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("spark-pi-it-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        for d in ["home", "project", "data", "tmp"] {
            fs::create_dir_all(root.join(d)).unwrap();
        }
        let docker = root.join("docker");
        fs::write(&docker, FAKE_DOCKER).unwrap();
        fs::set_permissions(&docker, fs::Permissions::from_mode(0o755)).unwrap();
        fs::write(root.join("tiny.gguf"), tiny_model()).unwrap();
        Self { root }
    }

    fn spark(&self, args: &[&str]) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_spark"));
        c.args(args)
            .current_dir(self.root.join("project"))
            .env("HOME", self.root.join("home"))
            .env("TMPDIR", self.root.join("tmp"))
            .env("PIBOX_DOCKER", self.root.join("docker"))
            .env("PIBOX_DATA_DIR", self.root.join("data"))
            .env("FAKE_LOG", self.root.join("log"))
            .env_remove("PIBOX_CONFIG")
            .env_remove("FAKE_RUN")
            .env_remove("SPARK_API_KEY")
            .env_remove("SPARK_ALLOWED_HOSTS")
            .env_remove("XDG_CONFIG_HOME")
            .env_remove("XDG_DATA_HOME")
            .env_remove("XDG_CACHE_HOME");
        c
    }

    fn serve(&self, args: &[&str]) -> (Child, String) {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        drop(l);
        let mut p = self
            .spark(&["serve", "--model", "../tiny.gguf", "--addr", &addr])
            .args(args)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        for _ in 0..200 {
            if std::net::TcpStream::connect(&addr).is_ok() {
                break;
            }
            assert!(p.try_wait().unwrap().is_none(), "the server ended");
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        (p, format!("http://{addr}"))
    }

    fn read(&self, path: &str) -> String {
        fs::read_to_string(self.root.join(path)).unwrap_or_default()
    }
}

impl Drop for Env {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn text(o: &Output) -> String {
    format!(
        "{}\n{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

/// A one-layer qwen3 model of zeros with a byte tokenizer: loads and answers, with nonsense.
fn tiny_model() -> Vec<u8> {
    fn s(b: &mut Vec<u8>, v: &str) {
        b.extend((v.len() as u64).to_le_bytes());
        b.extend(v.as_bytes());
    }
    // GPT-2's printable stand-ins for the 256 bytes.
    let mut extra = 256;
    let mut tokens: Vec<String> = (0u32..256)
        .map(|b| {
            let c = if matches!(b, 33..=126 | 161..=172 | 174..=255) {
                b
            } else {
                extra += 1;
                extra - 1
            };
            char::from_u32(c).unwrap().to_string()
        })
        .collect();
    tokens.extend(["<|im_start|>", "<|im_end|>", "<|endoftext|>"].map(String::from));
    let n = tokens.len() as u64;

    let (mut kv, mut n_kv) = (Vec::new(), 0u64);
    let mut add = |k: &str, ty: u32, v: &[u8]| {
        s(&mut kv, k);
        kv.extend(ty.to_le_bytes());
        kv.extend(v);
        n_kv += 1;
    };
    let st = |v: &str| {
        let mut b = Vec::new();
        s(&mut b, v);
        b
    };
    add("general.architecture", 8, &st("qwen3"));
    for (k, v) in [
        ("block_count", 1u32),
        ("context_length", 512),
        ("embedding_length", 32),
        ("feed_forward_length", 32),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 16),
        ("attention.value_length", 16),
    ] {
        add(&format!("qwen3.{k}"), 4, &v.to_le_bytes());
    }
    let eps = "qwen3.attention.layer_norm_rms_epsilon";
    add(eps, 6, &1e-6f32.to_le_bytes());
    add("qwen3.rope.freq_base", 6, &1e6f32.to_le_bytes());
    add("tokenizer.ggml.model", 8, &st("gpt2"));
    add("tokenizer.ggml.pre", 8, &st("qwen2"));
    add("tokenizer.ggml.eos_token_id", 4, &257u32.to_le_bytes());
    let array = |ty: u32, len: u64, items: Vec<u8>| {
        let mut b = ty.to_le_bytes().to_vec();
        b.extend(len.to_le_bytes());
        b.extend(items);
        b
    };
    let list = tokens.iter().flat_map(|t| st(t)).collect();
    add("tokenizer.ggml.tokens", 9, &array(8, n, list));
    let types = (0..n)
        .flat_map(|i| if i < 256 { 1u32 } else { 3 }.to_le_bytes())
        .collect();
    add("tokenizer.ggml.token_type", 9, &array(4, n, types));
    add("tokenizer.ggml.merges", 9, &array(8, 0, vec![]));

    let (mut info, mut body) = (Vec::new(), Vec::new());
    let tensors: [(&str, &[u64]); 14] = [
        ("token_embd", &[32, n]),
        ("output_norm", &[32]),
        ("output", &[32, n]),
        ("blk.0.attn_norm", &[32]),
        ("blk.0.attn_q", &[32, 32]),
        ("blk.0.attn_k", &[32, 16]),
        ("blk.0.attn_v", &[32, 16]),
        ("blk.0.attn_output", &[32, 32]),
        ("blk.0.attn_q_norm", &[16]),
        ("blk.0.attn_k_norm", &[16]),
        ("blk.0.ffn_norm", &[32]),
        ("blk.0.ffn_gate", &[32, 32]),
        ("blk.0.ffn_up", &[32, 32]),
        ("blk.0.ffn_down", &[32, 32]),
    ];
    for (name, dims) in tensors {
        s(&mut info, &format!("{name}.weight"));
        info.extend((dims.len() as u32).to_le_bytes());
        info.extend(dims.iter().flat_map(|d| d.to_le_bytes()));
        info.extend(0u32.to_le_bytes());
        info.extend((body.len() as u64).to_le_bytes());
        body.resize(body.len() + 4 * dims.iter().product::<u64>() as usize, 0);
        body.resize(body.len().next_multiple_of(32), 0);
    }
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend(n_kv.to_le_bytes());
    out.extend(kv);
    out.extend(info);
    out.resize(out.len().next_multiple_of(32), 0);
    out.extend(body);
    out
}

/// `--model`: a server for the session. pi gets a key that chats but reaches nothing else, and the server is gone
/// afterwards.
#[test]
fn starts_and_stops_a_server() {
    let e = Env::new("own");
    let o = e
        .spark(&[
            "pi",
            "--sandbox",
            "docker",
            "--model",
            "../tiny.gguf",
            ".",
            "fix it",
            "--gpu",
        ])
        .output()
        .unwrap();
    let t = text(&o);
    assert_eq!(o.status.code(), Some(7), "the container's exit code: {t}");
    assert!(t.contains("chat=200"), "{t}");
    assert!(t.contains("stats=403 mcp=403"), "{t}");

    let log = e.read("log");
    let run = log.lines().last().unwrap();
    // The flag after the folder is pi's, not the engine's.
    assert!(run.ends_with("pi --model spark/tiny fix it --gpu"), "{run}");
    assert!(run.contains("--env SPARK_API_KEY "), "{run}");

    let models: serde_json::Value =
        serde_json::from_str(&e.read("data/home/.pi/agent/models.json")).unwrap();
    let p = &models["providers"]["spark"];
    assert_eq!(p["apiKey"], "$SPARK_API_KEY");
    // Not the engine's default of 4096, nor more than the model was trained with.
    assert_eq!(p["models"][0]["contextWindow"], 512, "{p}");

    let port = p["baseUrl"].as_str().unwrap();
    let port = port.trim_end_matches("/v1").rsplit(':').next().unwrap();
    assert!(
        std::net::TcpStream::connect(format!("127.0.0.1:{port}")).is_err(),
        "the server still runs"
    );
    let left: Vec<_> = fs::read_dir(e.root.join("tmp")).unwrap().collect();
    assert!(left.is_empty(), "{left:?}");
}

/// No model named: pi lists every model of the folder, a file added later appears, and a chat loads the one it names.
#[test]
fn lists_the_folder_and_loads_on_request() {
    let e = Env::new("folder");
    let dir = e.root.join("models");
    fs::create_dir(&dir).unwrap();
    for f in ["one", "two"] {
        fs::write(dir.join(f).with_extension("gguf"), tiny_model()).unwrap();
    }
    fs::write(
        e.root.join("steps"),
        r#"cp "$models" "$FAKE_LOG.before"
cp ../tiny.gguf ../models/three.gguf
i=0; while [ $i -lt 40 ] && ! grep -q '"three"' "$models"; do sleep 0.5; i=$((i+1)); done
echo "named=$(ask /v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"two","messages":[{"role":"user","content":"hi"}],"max_tokens":2}')"
echo "reply=$(cat "$FAKE_LOG.body")"
i=0; while [ $i -lt 40 ] && ! grep -A3 '"models"' "$models" | grep -q '"two"'; do sleep 0.5; i=$((i+1)); done
"#,
    )
    .unwrap();
    let o = e
        .spark(&[
            "pi",
            "--sandbox",
            "docker",
            "--models-dir",
            "../models",
            "--ctx",
            "300",
        ])
        .env("FAKE_RUN", e.root.join("steps"))
        .output()
        .unwrap();
    let t = text(&o);
    assert_eq!(o.status.code(), Some(7), "{t}");
    let ids = |f: &str| -> Vec<String> {
        let v: serde_json::Value = serde_json::from_str(&e.read(f)).unwrap();
        let list = v["providers"]["spark"]["models"].as_array().unwrap();
        assert!(list.iter().all(|m| m["contextWindow"] == 300), "{list:?}");
        list.iter()
            .map(|m| m["id"].as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!(ids("log.before"), ["one", "two"]);
    assert!(
        t.contains("named=200") && t.contains(r#""model":"two""#),
        "{t}"
    );
    // The loaded model comes first.
    let after = ids("data/home/.pi/agent/models.json");
    assert_eq!(after[0], "two");
    assert!(after.contains(&"three".to_string()), "{after:?}");
    // Nothing was loaded at the start, so pi chose by itself.
    assert!(
        e.read("log").trim_end().ends_with(" pi"),
        "{}",
        e.read("log")
    );
}

/// The config file's address and key are used, its model list is not.
#[test]
fn finds_the_server_in_the_config() {
    if std::net::TcpStream::connect("127.0.0.1:8080").is_ok() {
        eprintln!("SKIP: something listens on the default address, which comes first");
        return;
    }
    let e = Env::new("config");
    let (mut p, url) = e.serve(&["--api-key", "root-0123456789"]);
    fs::write(
        e.root.join("config.json"),
        format!(
            r#"{{"model": "local/stale", "providers": {{"local": {{"baseUrl": "{url}/v1", "api": "openai-completions",
               "apiKey": "root-0123456789", "models": [{{"id": "stale"}}]}}}}}}"#
        ),
    )
    .unwrap();
    let o = e
        .spark(&["pi", "--sandbox", "docker", "--config", "../config.json"])
        .output();
    let _ = p.kill();
    let _ = p.wait();
    let t = text(&o.unwrap());
    assert!(t.contains("chat=200"), "{t}");
    assert!(e.read("log").contains("pi --model spark/tiny"));
    let models = e.read("data/home/.pi/agent/models.json");
    assert!(
        !models.contains("stale") && !models.contains("root-"),
        "{models}"
    );
}

/// `--url` with a server on this machine: `--no-auth` accepts the container's name for it, a key is asked for.
#[test]
fn uses_a_running_server() {
    let e = Env::new("url");
    let (mut open, url) = e.serve(&["--no-auth", "--ctx", "256"]);
    let (mut keyed, keyed_url) = e.serve(&["--api-key", "root-0123456789"]);
    let a = e
        .spark(&["pi", "--sandbox", "docker", "--url", &format!("{url}/v1/")])
        .output();
    let b = e
        .spark(&["pi", "--sandbox", "docker", "--url", &keyed_url])
        .output();
    let c = e
        .spark(&[
            "pi",
            "--sandbox",
            "docker",
            "--url",
            &keyed_url,
            "--api-key",
            "root-0123456789",
        ])
        .output();
    for p in [&mut open, &mut keyed] {
        let _ = p.kill();
        let _ = p.wait();
    }
    let (a, b, c) = (a.unwrap(), b.unwrap(), c.unwrap());
    assert_eq!(a.status.code(), Some(7), "{}", text(&a));
    assert!(text(&a).contains("host=host.docker.internal:"));
    assert!(text(&a).contains("chat=200"), "{}", text(&a));
    assert_eq!(b.status.code(), Some(1));
    assert!(text(&b).contains("needs an API key"), "{}", text(&b));
    assert!(text(&c).contains("chat=200"), "{}", text(&c));
}

#[test]
fn a_model_that_does_not_load_is_reported() {
    let e = Env::new("bad");
    let o = e
        .spark(&["pi", "--sandbox", "docker", "--model", "none.gguf"])
        .output()
        .unwrap();
    assert!(text(&o).contains("none.gguf"), "{}", text(&o));
    // The header is fine, so only the server finds out.
    let mut m = tiny_model();
    let at = m.windows(5).position(|w| w == b"qwen2").unwrap();
    m[at..at + 5].copy_from_slice(b"other");
    fs::write(e.root.join("odd.gguf"), m).unwrap();
    let o = e
        .spark(&["pi", "--sandbox", "docker", "--model", "../odd.gguf"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(1));
    let t = text(&o);
    assert!(
        t.contains("ended while loading") && t.contains("pre-tokenizer 'other'"),
        "{t}"
    );
    assert!(!e.read("log").contains("run "), "no container was started");
}

/// The built-in sandbox with a script as pi: it reaches the server and its project, and nothing of the user's.
#[test]
fn the_built_in_sandbox_holds() {
    let e = Env::new("native");
    let pi = e.root.join("pi");
    fs::create_dir_all(&pi).unwrap();
    fs::write(e.root.join("home/secret"), "s3cret").unwrap();
    let script = r#"#!/bin/sh
echo "project=$(echo x > made && cat made)"
echo "home=$(echo y > "$HOME/made" && cat "$HOME/made") tmp=$(echo z > "$TMPDIR/t" && cat "$TMPDIR/t")"
cat ../home/secret; ls ../home; ls ..
echo x > ../home/written; echo x >> ../home/secret; ln ../home/secret stolen; rm -f ../tiny.gguf
echo "leak=$LEAK"
base=$(sed -n 's|.*"baseUrl": "\(.*\)".*|\1|p' "$HOME/.pi/agent/models.json")
echo "chat=$(curl -s -m 60 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $SPARK_API_KEY" \
  -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}' \
  "$base/chat/completions")"
echo "args=$*"
exit 7
"#;
    fs::write(pi.join("pi"), script).unwrap();
    fs::set_permissions(pi.join("pi"), fs::Permissions::from_mode(0o755)).unwrap();
    let o = e
        .spark(&["pi", "--model", "../tiny.gguf", ".", "hello"])
        .env("SPARK_PI_DIR", &pi)
        .env("LEAK", "s3cret")
        .output()
        .unwrap();
    let t = text(&o);
    // A test run that is sandboxed itself, or an old kernel.
    if t.contains("the built-in sandbox does not work here") {
        assert!(!t.contains("args="), "pi ran without a sandbox: {t}");
        return eprintln!("SKIP: {t}");
    }
    assert_eq!(o.status.code(), Some(7), "{t}");
    for want in ["project=x", "home=y tmp=z", "leak=\n", "chat=200", "hello"] {
        assert!(t.contains(want), "{want}: {t}");
    }
    assert!(!t.contains("s3cret") && !t.contains("tiny.gguf\n"), "{t}");
    assert_eq!(e.read("home/secret"), "s3cret");
    assert!(!e.root.join("home/written").exists());
    assert!(e.root.join("tiny.gguf").exists());
    assert_eq!(e.read("project/stolen"), "");
}

/// A signal to `spark pi` alone (not to the terminal's whole group) still stops the server.
#[test]
fn sigterm_stops_the_server() {
    let e = Env::new("term");
    let d = e.root.join("docker");
    fs::write(&d, FAKE_DOCKER.replace("exit 7", "exec sleep 60")).unwrap();
    let mut p = e
        .spark(&["pi", "--sandbox", "docker", "--model", "../tiny.gguf"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    for _ in 0..600 {
        if e.read("log").contains("run ") || p.try_wait().unwrap().is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(e.read("log").contains("run "));
    let kill = Command::new("kill").arg(p.id().to_string()).status();
    assert!(kill.unwrap().success());
    assert_eq!(p.wait().unwrap().code(), Some(143));
    assert!(
        fs::read_dir(e.root.join("tmp")).unwrap().next().is_none(),
        "the server was not cleaned up"
    );
}
