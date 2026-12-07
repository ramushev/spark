//! Bounded local history for generation requests. The HTTP reader registers a request before queuing it.

use crate::chat::Think;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs::{self, DirBuilder, OpenOptions},
    io::{self, Write},
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

const HISTORY: usize = 100;
const REQUEST_BYTES: usize = 256 << 10;
const OUTPUT_BYTES: usize = 128 << 10;

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Status {
    Queued,
    Reading,
    Generating,
    Completed,
    Failed,
    Interrupted,
}

impl Status {
    fn active(self) -> bool {
        matches!(self, Self::Queued | Self::Reading | Self::Generating)
    }
}

#[derive(Serialize, Deserialize)]
struct Summary {
    id: String,
    at: u64,
    route: String,
    model: String,
    client: String,
    status: Status,
    finish: String,
    completion_tokens: usize,
}

#[derive(Serialize, Deserialize)]
struct Entry {
    #[serde(flatten)]
    summary: Summary,
    request: String,
    reasoning: String,
    response: String,
    tool_calls: String,
    error: String,
    truncated: bool,
    #[serde(skip)]
    archived: bool,
}

type SharedEntry = Arc<Mutex<Entry>>;

#[derive(Default)]
struct History {
    entries: Vec<SharedEntry>,
    storage_error: bool,
}

pub struct LogBook {
    dir: PathBuf,
    history: Mutex<History>,
}

impl LogBook {
    pub fn open(root: &Path, addr: SocketAddr) -> Arc<Self> {
        let dir = root.join(addr.to_string().replace(':', "_"));
        let mut history = History::default();
        let mut builder = DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        let files = builder.create(&dir).and_then(|()| fs::read_dir(&dir));
        match files {
            Ok(files) => {
                let mut files: Vec<_> = files
                    .flatten()
                    .map(|f| f.path())
                    .filter(|p| {
                        p.extension().is_some_and(|x| x == "json")
                            && p.file_stem().and_then(|s| s.to_str()).is_some_and(log_id)
                    })
                    .collect();
                files.sort_unstable();
                for path in files.into_iter().rev() {
                    if history.entries.len() == HISTORY {
                        history.storage_error |= fs::remove_file(path).is_err();
                        continue;
                    }
                    // A partial write only ever lives in the temporary file, never in the history.
                    let Ok(bytes) = fs::read(&path) else {
                        history.storage_error = true;
                        continue;
                    };
                    let Ok(mut entry) = serde_json::from_slice::<Entry>(&bytes) else {
                        history.storage_error = true;
                        continue;
                    };
                    if path.file_stem().and_then(|s| s.to_str()) != Some(&entry.summary.id) {
                        history.storage_error = true;
                        continue;
                    }
                    if entry.summary.status.active() {
                        entry.summary.status = Status::Interrupted;
                        entry.error = "Server stopped before the request finished.".into();
                    }
                    entry.archived = true;
                    history.entries.push(Arc::new(Mutex::new(entry)));
                }
            }
            Err(_) => history.storage_error = true,
        }
        Arc::new(Self {
            dir,
            history: Mutex::new(history),
        })
    }

    pub fn begin(self: &Arc<Self>, n: usize, route: &str, client: &str, body: &[u8]) -> Trace {
        let at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        let id = format!("{at:016}-{:010}-{n:010}", std::process::id());
        let (model, body) = match serde_json::from_slice::<Value>(body) {
            Ok(mut body) => {
                let model = body["model"].as_str().unwrap_or_default().to_owned();
                omit_inline_media(&mut body);
                (model, body.to_string())
            }
            Err(_) => (String::new(), String::from_utf8_lossy(body).into_owned()),
        };
        let mut entry = Entry {
            summary: Summary {
                id,
                at,
                route: route.into(),
                model: String::new(),
                client: client.into(),
                status: Status::Queued,
                finish: String::new(),
                completion_tokens: 0,
            },
            request: String::new(),
            reasoning: String::new(),
            response: String::new(),
            tool_calls: String::new(),
            error: String::new(),
            truncated: false,
            archived: false,
        };
        entry.truncated = append(&mut entry.request, &body, REQUEST_BYTES);
        entry.truncated |= append(&mut entry.summary.model, &model, 1024);
        let failed = self.save(&entry).is_err();
        let entry = Arc::new(Mutex::new(entry));
        let mut history = self.history.lock().unwrap();
        history.storage_error |= failed;
        history.entries.push(entry.clone());
        Trace {
            book: self.clone(),
            entry,
        }
    }

    pub fn list(&self) -> Value {
        let history = self.history.lock().unwrap();
        let mut entries: Vec<_> = history
            .entries
            .iter()
            .map(|e| {
                let e = e.lock().unwrap();
                (e.summary.at, e.summary.id.clone(), json!(e.summary))
            })
            .collect();
        entries.sort_unstable_by(|a, b| (b.0, &b.1).cmp(&(a.0, &a.1)));
        json!({ "requests": entries.into_iter().map(|(_, _, summary)| summary).collect::<Vec<_>>(),
            "storage_error": history.storage_error, "history_limit": HISTORY })
    }

    pub fn detail(&self, id: &str) -> Option<Value> {
        let history = self.history.lock().unwrap();
        for entry in &history.entries {
            let entry = entry.lock().unwrap();
            if entry.summary.id == id {
                return Some(json!(*entry));
            }
        }
        None
    }

    fn save(&self, entry: &Entry) -> io::Result<()> {
        let file = self.dir.join(&entry.summary.id);
        let temp = file.with_extension("tmp");
        let mut options = OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        {
            let mut f = options.open(&temp)?;
            serde_json::to_writer(&mut f, entry)?;
            f.flush()?;
        }
        fs::rename(temp, file.with_extension("json"))
    }

    fn trim(&self, history: &mut History) {
        let mut finished: Vec<_> = history
            .entries
            .iter()
            .filter_map(|e| {
                let e = e.lock().unwrap();
                e.archived.then(|| e.summary.id.clone())
            })
            .collect();
        if finished.len() <= HISTORY {
            return;
        }
        finished.sort_unstable();
        let excess = finished.len() - HISTORY;
        let expired = &finished[..excess];
        history.entries.retain(|e| {
            expired
                .binary_search(&e.lock().unwrap().summary.id)
                .is_err()
        });
        for id in expired {
            match fs::remove_file(self.dir.join(id).with_extension("json")) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(_) => history.storage_error = true,
            }
        }
    }
}

pub struct Trace {
    book: Arc<LogBook>,
    entry: SharedEntry,
}

impl Trace {
    pub fn set_model(&self, model: &str) {
        let mut entry = self.entry.lock().unwrap();
        entry.summary.model = model.to_owned();
    }

    pub fn reading(&self) {
        self.entry.lock().unwrap().summary.status = Status::Reading;
    }

    pub fn prefill(&self) -> OnPrefill {
        OnPrefill(self.entry.clone())
    }

    pub fn generating(&self) {
        self.entry.lock().unwrap().summary.status = Status::Generating;
    }

    pub fn parts(&self, reasoning: &str, response: &str) {
        if reasoning.is_empty() && response.is_empty() {
            return;
        }
        let mut entry = self.entry.lock().unwrap();
        let cut = append(&mut entry.reasoning, reasoning, OUTPUT_BYTES)
            | append(&mut entry.response, response, OUTPUT_BYTES);
        entry.truncated |= cut;
    }

    pub fn output(&self, reasoning: &str, response: &str, tools: &str) {
        let mut entry = self.entry.lock().unwrap();
        entry.reasoning.clear();
        entry.response.clear();
        let cut = append(&mut entry.reasoning, reasoning, OUTPUT_BYTES)
            | append(&mut entry.response, response, OUTPUT_BYTES)
            | append(&mut entry.tool_calls, tools, OUTPUT_BYTES);
        entry.truncated |= cut;
    }

    pub fn complete(&self, last: &crate::serve::Last, disconnected: bool) {
        let mut entry = self.entry.lock().unwrap();
        entry.summary.finish.clone_from(&last.finish);
        entry.summary.completion_tokens = last.completion_tokens;
        entry.summary.status = match last.finish.as_str() {
            "error" => Status::Failed,
            _ if disconnected => Status::Interrupted,
            _ => Status::Completed,
        };
    }

    pub fn fail(&self, message: &str) {
        let mut entry = self.entry.lock().unwrap();
        entry.summary.status = Status::Failed;
        entry.truncated |= append(&mut entry.error, message, OUTPUT_BYTES);
    }
}

/// The parallel scheduler holds this while a request is queued for a slot.
pub struct OnPrefill(SharedEntry);

impl OnPrefill {
    pub fn start(&self) {
        self.0.lock().unwrap().summary.status = Status::Reading;
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        let failed = {
            let mut entry = self.entry.lock().unwrap();
            if entry.summary.status.active() {
                entry.summary.status = Status::Interrupted;
            }
            let failed = self.book.save(&entry).is_err();
            entry.archived = true;
            failed
        };
        let mut history = self.book.history.lock().unwrap();
        history.storage_error |= failed;
        self.book.trim(&mut history);
    }
}

/// The models that produce inline think tags use the same splitter as Spark's wire response.
pub struct LogOutput<'a> {
    trace: Option<&'a Trace>,
    open: bool,
    tags: (&'static str, &'static str),
    think: Think,
}

impl<'a> LogOutput<'a> {
    pub fn new(trace: Option<&'a Trace>, open: bool) -> Self {
        Self::tagged(trace, open, Think::TAGS)
    }

    pub fn tagged(
        trace: Option<&'a Trace>,
        open: bool,
        tags: (&'static str, &'static str),
    ) -> Self {
        Self {
            trace,
            open,
            tags,
            think: Think::tagged(open, tags),
        }
    }

    pub fn push(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        if let Some(trace) = self.trace {
            let (reasoning, response) = self.think.feed(text);
            trace.parts(&reasoning, &response);
        }
    }

    pub fn finish(&self, text: &str, tools: Option<&[(String, String)]>) {
        if let Some(trace) = self.trace {
            let mut think = Think::tagged(self.open, self.tags);
            let (mut reasoning, mut response) = think.feed(text);
            let (r, a) = think.finish();
            reasoning.push_str(&r);
            response.push_str(&a);
            trace.output(&reasoning, &response, &tool_json(tools.unwrap_or_default()));
        }
    }
}

pub fn tool_json(tools: &[(String, String)]) -> String {
    if tools.is_empty() {
        return String::new();
    }
    let calls: Vec<_> = tools
        .iter()
        .map(|(name, arguments)| json!({"name": name, "arguments": arguments}))
        .collect();
    serde_json::to_string(&calls).unwrap_or_default()
}

fn append(target: &mut String, value: &str, limit: usize) -> bool {
    let end = value.floor_char_boundary(limit.saturating_sub(target.len()).min(value.len()));
    target.push_str(&value[..end]);
    end < value.len()
}

fn log_id(id: &str) -> bool {
    let parts = id.split('-');
    parts.clone().count() == 3
        && parts
            .into_iter()
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
}

fn omit_inline_media(value: &mut Value) {
    match value {
        Value::Array(items) => items.iter_mut().for_each(omit_inline_media),
        Value::Object(fields) => {
            if fields.get("type").and_then(Value::as_str) == Some("base64")
                && let Some(data) = fields.get_mut("data")
            {
                *data = "[inline media omitted]".into();
            }
            fields.values_mut().for_each(omit_inline_media);
        }
        Value::String(text)
            if [
                "data:image/",
                "data:audio/",
                "data:video/",
                "data:application/",
            ]
            .iter()
            .any(|prefix| text.starts_with(prefix)) =>
        {
            *text = "[inline media omitted]".into();
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(name: &str) -> Self {
            Self(
                std::env::temp_dir()
                    .join(format!("spark-request-log-{name}-{}", std::process::id())),
            )
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn records_live_parts_and_reopens_finished_requests() {
        let root = TestDir::new("live");
        let addr = "127.0.0.1:8080".parse().unwrap();
        let book = LogBook::open(&root.0, addr);
        let body = br#"{"model":"requested","messages":[{"role":"user","content":[{"type":"text","text":"Hello"},{"type":"image_url","image_url":{"url":"data:image/png;base64,secret"}}]}]}"#;
        let trace = book.begin(1, "/v1/chat/completions", "client", body);
        let list = book.list();
        let id = list["requests"][0]["id"].as_str().unwrap();
        assert_eq!(list["requests"][0]["status"], "queued");
        assert!(list["requests"][0].get("request").is_none());
        trace.set_model("served");
        trace.prefill().start();
        assert_eq!(book.detail(id).unwrap()["status"], "reading");
        trace.generating();
        let mut output = LogOutput::new(Some(&trace), true);
        output.push("Plan the answer</thi");
        assert_eq!(book.detail(id).unwrap()["reasoning"], "Plan the answer");
        output.push("nk>\nHere");
        assert_eq!(book.detail(id).unwrap()["response"], "Here");
        output.finish("Plan the answer</think>\nHere is my answer.", None);
        trace.complete(
            &crate::serve::Last {
                completion_tokens: 14,
                finish: "stop".into(),
                ..Default::default()
            },
            false,
        );
        drop(trace);
        drop(book);

        let book = LogBook::open(&root.0, addr);
        let entry = book.detail(id).unwrap();
        assert_eq!(entry["status"], "completed");
        assert_eq!(entry["model"], "served");
        assert_eq!(entry["completion_tokens"], 14);
        assert_eq!(entry["reasoning"], "Plan the answer");
        assert_eq!(entry["response"], "Here is my answer.");
        let request = entry["request"].as_str().unwrap();
        assert!(request.contains("Hello") && request.contains("inline media omitted"));
        assert!(!request.contains("secret"));
    }

    #[test]
    fn keeps_active_requests_and_limits_finished_history() {
        let root = TestDir::new("history");
        let addr = "127.0.0.1:8080".parse().unwrap();
        let book = LogBook::open(&root.0, addr);
        let first = book.begin(0, "/v1/messages", "open", b"{}");
        let id = book.list()["requests"][0]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        for n in 1..=HISTORY + 1 {
            let trace = book.begin(n, "/v1/messages", "open", b"{}");
            trace.fail("no model loaded");
        }
        let list = book.list();
        assert_eq!(list["requests"].as_array().unwrap().len(), HISTORY + 1);
        assert_eq!(book.detail(&id).unwrap()["status"], "queued");
        assert_eq!(list["requests"][0]["status"], "failed");
        assert_eq!(
            book.detail(list["requests"][0]["id"].as_str().unwrap())
                .unwrap()["error"],
            "no model loaded"
        );

        let resumed = LogBook::open(&root.0, addr);
        assert_eq!(
            resumed.list()["requests"].as_array().unwrap().len(),
            HISTORY
        );
        drop(first);
    }

    #[test]
    fn a_saved_request_without_a_final_update_is_interrupted_after_restart() {
        let root = TestDir::new("restart");
        let addr = "127.0.0.1:8080".parse().unwrap();
        let book = LogBook::open(&root.0, addr);
        let _running = book.begin(0, "/v1/messages", "open", br#"{"messages":[]}"#);
        let id = book.list()["requests"][0]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        let resumed = LogBook::open(&root.0, addr);
        assert_eq!(resumed.detail(&id).unwrap()["status"], "interrupted");
        assert_eq!(
            resumed.detail(&id).unwrap()["request"],
            r#"{"messages":[]}"#
        );
    }
}
