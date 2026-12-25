//! `spark pi`: the pi coding agent in a container (the `pibox` crate), connected to a Spark server.
//!
//! The server is one that already runs, here or on another machine, or a private one started for the session. A
//! private server is a child process with keys of its own: pi gets a customer key, which reaches only the chat API and
//! the model list, so the agent can load a listed model but cannot call the MCP tools that run outside the container.

use anyhow::{Context, bail, ensure};
use pibox::{Provider, Session, config::rewrite_loopback};
use serde_json::{Value, json};
use std::ffi::OsString;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

/// The address `spark serve` listens on by default.
pub const DEFAULT_URL: &str = "http://127.0.0.1:8080";

/// The context of a private server when `--ctx` is not given. pi's instructions, its tools and a few files do not fit
/// in the engine's default of 4096 tokens.
pub const DEFAULT_CTX: usize = 32768;

/// How often a running session asks its server for the models.
const REFRESH: Duration = Duration::from_secs(5);

/// The variable that holds pi's key in the container.
const KEY_ENV: &str = "SPARK_API_KEY";

/// The models a server offers, the loaded one first, each with its context length.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Models {
    pub list: Vec<(String, Option<u64>)>,
    /// The first of `list` is loaded (or loading).
    pub loaded: bool,
}

/// Reads a `/v1/models` answer. `None`: not a Spark server.
pub fn parse_models(v: &Value) -> Option<Models> {
    let data = v["data"].as_array()?;
    if data.iter().any(|m| m["owned_by"] != "spark") {
        return None;
    }
    // Servers before `loaded` was added give only the loaded model a `meta`.
    let loaded = data
        .first()
        .is_some_and(|m| m["loaded"].as_bool().unwrap_or(m["meta"].is_object()));
    let ctx = |m: &Value| m["meta"]["n_ctx"].as_u64().filter(|&n| n > 0);
    let first = data.first().and_then(ctx);
    Some(Models {
        list: data
            .iter()
            .filter_map(|m| Some((m["id"].as_str()?.to_string(), ctx(m).or(first))))
            .collect(),
        loaded,
    })
}

/// A server address as the user may type it, without `/v1` or a trailing slash.
pub fn base_url(url: &str) -> String {
    let url = url.trim().trim_end_matches('/');
    let url = url.strip_suffix("/v1").unwrap_or(url).trim_end_matches('/');
    if url.contains("://") {
        url.to_string()
    } else {
        format!("http://{url}")
    }
}

/// pi's settings for the Spark server at `base`. pi starts with the loaded model, else with its own default.
pub fn provider(base: &str, models: &Models, key: Option<&str>) -> Provider {
    let list: Vec<Value> = models
        .list
        .iter()
        .map(|(id, ctx)| match ctx {
            Some(n) => json!({"id": id, "contextWindow": n}),
            None => json!({"id": id}),
        })
        .collect();
    Provider {
        name: "spark".into(),
        model: models
            .list
            .first()
            .filter(|_| models.loaded)
            .map(|m| m.0.clone()),
        settings: json!({
            "name": "Spark",
            "baseUrl": format!("{base}/v1"),
            "api": "openai-completions",
            "apiKey": key.map_or("none".into(), |_| format!("${KEY_ENV}")),
            "models": list,
        }),
        env: key
            .map(|k| (KEY_ENV.to_string(), k.to_string()))
            .into_iter()
            .collect(),
    }
}

/// How pi reaches its server, as seen from this machine.
#[derive(Clone)]
pub struct Link {
    pub base: String,
    pub key: Option<String>,
}

enum Answer {
    Ok(Value),
    Refused(u16, String),
}

/// `GET base/path`. `host` replaces the `Host` header.
fn get(
    base: &str,
    path: &str,
    key: Option<&str>,
    host: Option<&str>,
    timeout: Duration,
) -> anyhow::Result<Answer> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        // The container connects directly, so a proxy set for this shell must not hide a server it cannot reach.
        .proxy(None)
        .timeout_global(Some(timeout))
        .http_status_as_error(false)
        .build()
        .into();
    let mut r = agent.get(format!("{base}{path}"));
    if let Some(key) = key {
        r = r.header("Authorization", format!("Bearer {key}"));
    }
    if let Some(host) = host {
        r = r.header("Host", host);
    }
    let mut r = r.call()?;
    let text = r.body_mut().read_to_string()?;
    match r.status().as_u16() {
        200 => Ok(Answer::Ok(serde_json::from_str(&text)?)),
        n => Ok(Answer::Refused(n, text)),
    }
}

/// The settings for the server of `link`, once it is ready for pi.
pub fn connect(link: &Link, session: &Session) -> anyhow::Result<Provider> {
    let (base, key) = (&link.base, link.key.as_deref());
    let mut waiting = false;
    let models = loop {
        let v = match get(base, "/v1/models", key, None, Duration::from_secs(10))
            .with_context(|| format!("no Spark server answers at {base}"))?
        {
            Answer::Ok(v) => v,
            Answer::Refused(401, _) => bail!(
                "the server at {base} needs an API key: pass --api-key KEY or set {KEY_ENV} (a key from its --api-keys file is best, as the agent can read it)"
            ),
            Answer::Refused(n, _) => bail!("{base}/v1/models answered HTTP {n}"),
        };
        let models = parse_models(&v).with_context(|| format!("{base} is not a Spark server"))?;
        // A model that is still loading is listed, but its context length is final only after the load.
        if !matches!(
            get(base, "/health", None, None, Duration::from_secs(10))?,
            Answer::Refused(503, b) if b.contains("loading")
        ) {
            break models;
        }
        if !waiting {
            crate::say!("waiting for {base} to load its model");
            waiting = true;
        }
        std::thread::sleep(Duration::from_millis(500));
    };
    let Some((_, ctx)) = models.list.first() else {
        bail!("{base} has no models this key can use; add one on its Settings page");
    };
    if let Some(n) = ctx.filter(|&n| n < 16384) {
        crate::say!(
            "warning: {base} gives its models a context of {n} tokens, little for a coding agent. Start it with a larger --ctx, such as {DEFAULT_CTX}"
        );
    }
    reachable(base, key, session)?;
    Ok(provider(base, &models, key))
}

/// A Spark server that already runs: the default local address, then the addresses in pibox's config file (its model
/// lists are not used). `key` is for the local one, and for the others when the config has none.
pub fn find(session: &Session, key: Option<String>) -> Option<Link> {
    let local = (DEFAULT_URL.to_string(), None);
    std::iter::once(local)
        .chain(session.provider_addresses())
        .map(|(url, own)| Link {
            base: base_url(&url),
            key: own.filter(|k| k != "none").or_else(|| key.clone()),
        })
        .find(|l| {
            let key = l.key.as_deref();
            match get(&l.base, "/v1/models", key, None, Duration::from_secs(2)) {
                Ok(Answer::Ok(v)) => parse_models(&v).is_some(),
                // Spark's answer to a missing or wrong key; `connect` explains it.
                Ok(Answer::Refused(401, b)) => b.contains("Missing or wrong API key."),
                _ => false,
            }
        })
}

/// A server on this machine's loopback address is a different name, and on Linux a different address, seen from the
/// container. Finds out here what pi would only report as a failed request.
fn reachable(base: &str, key: Option<&str>, session: &Session) -> anyhow::Result<()> {
    let alias = session.runtime().host_alias();
    let Some(inside) = rewrite_loopback(base, alias) else {
        return Ok(());
    };
    let host = inside.split_once("://").map_or("", |x| x.1);
    ensure!(
        matches!(
            get(base, "/v1/models", key, Some(host), Duration::from_secs(10))?,
            Answer::Ok(_)
        ),
        "the server at {base} refuses requests from the container: restart it with this version of Spark, or with --allowed-hosts {alias}"
    );
    if cfg!(target_os = "linux")
        && let Some(ip) = bridge_address(session)
    {
        let port = port_of(base);
        ensure!(
            TcpStream::connect_timeout(&SocketAddr::new(ip, port), Duration::from_secs(2)).is_ok(),
            "the server at {base} listens only on this machine's loopback address, which a container cannot reach. Restart it with --addr {ip}:{port} and pass --url http://{ip}:{port}, or pass --model FILE to start one for this session"
        );
    }
    Ok(())
}

fn port_of(base: &str) -> u16 {
    let host = base.split_once("://").map_or(base, |x| x.1);
    host.rsplit_once(':')
        .and_then(|(_, p)| p.split('/').next()?.parse().ok())
        .unwrap_or(if base.starts_with("https") { 443 } else { 80 })
}

/// The first IPv4 address in the runtime's list.
fn first_ipv4(text: &str) -> Option<IpAddr> {
    text.split_whitespace()
        .find_map(|a| a.parse::<Ipv4Addr>().ok())
        .map(IpAddr::V4)
}

/// The address of this machine on the containers' network, when the runtime runs natively here. Docker Desktop has
/// that network in its VM, where the address cannot be bound, and forwards the loopback address instead.
fn bridge_address(session: &Session) -> Option<IpAddr> {
    let out = session.runtime().host_addresses().output().ok()?;
    let ip = first_ipv4(&String::from_utf8_lossy(&out.stdout))?;
    TcpListener::bind((ip, 0)).is_ok().then_some(ip)
}

fn random_key() -> anyhow::Result<String> {
    let mut b = [0u8; 24];
    getrandom::getrandom(&mut b).map_err(|e| anyhow::anyhow!("no random key: {e}"))?;
    Ok(b.iter().map(|b| format!("{b:02x}")).collect())
}

/// `spark serve` for one session: its own port, keys and log, stopped when dropped.
pub struct Server {
    child: Child,
    link: Link,
    /// Holds the log. Removed at the end unless the server failed.
    dir: PathBuf,
    failed: bool,
}

impl Server {
    /// The server's command line. `engine` are the model and engine flags to pass on.
    pub fn args(addr: &str, keys: &Path, alias: &str, engine: &[OsString]) -> Vec<OsString> {
        let mut a: Vec<OsString> = [
            "serve",
            "--addr",
            addr,
            "--no-webui",
            "--keys-load-models",
            "--allowed-hosts",
        ]
        .map(OsString::from)
        .into();
        // `--api-key` without a value reads the admin key from the environment.
        a.extend([alias.into(), "--api-key".into(), "--api-keys".into()]);
        a.push(keys.into());
        a.extend_from_slice(engine);
        a
    }

    /// Starts the server and waits until it answers and, with `loads`, until its model is loaded. `stop`: a signal
    /// asked this process to end.
    pub fn start(
        session: &Session,
        engine: &[OsString],
        loads: bool,
        stop: &AtomicBool,
    ) -> anyhow::Result<Server> {
        let ip = if cfg!(target_os = "linux") {
            bridge_address(session)
        } else {
            None
        }
        .unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST));
        // The port is free again before the server binds it; if another program takes it, the server says so.
        let addr = TcpListener::bind((ip, 0))?.local_addr()?.to_string();
        let (admin, key) = (random_key()?, random_key()?);

        let dir = std::env::temp_dir().join(format!("spark-pi-{}", random_key()?));
        let mut b = std::fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut b, 0o700);
        b.create(&dir)
            .with_context(|| format!("creating {}", dir.display()))?;
        let (keys, log) = (dir.join("keys"), dir.join("server.log"));
        let spawned = (|| {
            std::fs::write(&keys, format!("pi {key}\n"))?;
            let out = std::fs::File::create(&log)?;
            Command::new(std::env::current_exe()?)
                .args(Self::args(
                    &addr,
                    &keys,
                    session.runtime().host_alias(),
                    engine,
                ))
                .env(KEY_ENV, admin)
                .stdin(Stdio::null())
                .stdout(out.try_clone()?)
                .stderr(out)
                .spawn()
        })();
        let child = match spawned {
            Ok(c) => c,
            Err(e) => {
                let _ = std::fs::remove_dir_all(&dir);
                return Err(e).context("starting the server");
            }
        };
        let mut s = Server {
            child,
            link: Link {
                base: format!("http://{addr}"),
                key: Some(key),
            },
            dir,
            failed: false,
        };
        crate::say!(
            "{} (log: {})",
            if loads {
                "loading the model"
            } else {
                "starting a server; pi's /model lists your models, and the first message loads the chosen one"
            },
            log.display()
        );
        let t0 = Instant::now();
        loop {
            if stop.load(Relaxed) {
                bail!("stopped");
            }
            if let Some(status) = s.exited() {
                let text = std::fs::read(&log).unwrap_or_default();
                bail!(
                    "the server ended while loading ({status}):\n{}",
                    tail(&String::from_utf8_lossy(&text), 15)
                );
            }
            match get(&s.link.base, "/health", None, None, Duration::from_secs(2)) {
                Ok(Answer::Ok(_)) => break,
                Ok(Answer::Refused(503, _)) if !loads => break,
                _ => {}
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        // The server has read it.
        let _ = std::fs::remove_file(&keys);
        if loads {
            crate::say!("model ready in {:.0} s", t0.elapsed().as_secs_f64());
        }
        Ok(s)
    }

    pub fn link(&self) -> Link {
        self.link.clone()
    }

    /// The server's exit status if it has ended, which it never should by itself.
    pub fn exited(&mut self) -> Option<ExitStatus> {
        let s = self.child.try_wait().ok().flatten();
        self.failed |= s.is_some();
        s
    }

    pub fn log(&self) -> PathBuf {
        self.dir.join("server.log")
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        if self.exited().is_none() {
            // SIGTERM lets it save what it learned about the model's experts.
            terminate(&mut self.child, Duration::from_secs(10));
        }
        let _ = std::fs::remove_file(self.dir.join("keys"));
        if !self.failed {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

/// SIGTERM, then a kill after `wait`. On Windows the kill at once.
fn terminate(child: &mut Child, wait: Duration) {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        // SAFETY: a plain system call; the child has not been waited for, so the id is still its own.
        unsafe { kill(child.id() as i32, 15) };
        let end = Instant::now() + wait;
        while Instant::now() < end {
            if !matches!(child.try_wait(), Ok(None)) {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
    #[cfg(not(unix))]
    let _ = wait;
    let _ = child.kill();
    let _ = child.wait();
}

/// Sends the server's models whenever the list changes, until nobody listens. pi shows them when `/model` opens.
fn watch(link: Link) -> Receiver<Models> {
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let mut last = None;
        loop {
            // A server that is busy or away keeps the old list.
            if let Ok(Answer::Ok(v)) = get(
                &link.base,
                "/v1/models",
                link.key.as_deref(),
                None,
                Duration::from_secs(10),
            ) && let Some(m) = parse_models(&v)
                && !m.list.is_empty()
                && last.as_ref() != Some(&m)
            {
                last = Some(m.clone());
                if tx.send(m).is_err() {
                    return;
                }
            }
            std::thread::sleep(REFRESH);
        }
    });
    rx
}

/// Runs the container on this terminal, keeping pi's model list up to date, and returns its exit code.
pub fn run(session: &mut Session, link: Link, stop: &AtomicBool) -> anyhow::Result<i32> {
    let run = session.start()?;
    let mut c = run
        .spawn()
        .with_context(|| format!("cannot run {}", run.program))?;
    let models = watch(link.clone());
    loop {
        if let Some(s) = c.try_wait()? {
            return Ok(s.code().unwrap_or(1));
        }
        if stop.load(Relaxed) {
            terminate(&mut c, Duration::from_secs(15));
            return Ok(143);
        }
        if let Ok(m) = models.try_recv() {
            session.use_provider(provider(&link.base, &m, link.key.as_deref()));
            // On an error pi keeps the list it has.
            let _ = session.write_models();
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn tail(text: &str, n: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses() {
        for u in [
            "pc:8080",
            "http://pc:8080/",
            "http://pc:8080/v1",
            "http://pc:8080/v1/",
        ] {
            assert_eq!(base_url(u), "http://pc:8080", "{u}");
        }
        assert_eq!(port_of("http://pc:8080"), 8080);
        assert_eq!(port_of("https://pc"), 443);
        assert_eq!(
            first_ipv4("fd00::1 172.17.0.1 "),
            Some("172.17.0.1".parse().unwrap())
        );
        assert_eq!(first_ipv4(""), None);
    }

    #[test]
    fn models_of_a_server() {
        let v = json!({"data": [
            {"id": "a", "owned_by": "spark", "loaded": true, "meta": {"n_ctx": 8192}},
            {"id": "b", "owned_by": "spark", "loaded": false, "meta": {"n_ctx": 4096}}
        ]});
        let m = parse_models(&v).unwrap();
        assert!(m.loaded);
        assert_eq!(m.list, [("a".into(), Some(8192)), ("b".into(), Some(4096))]);
        // An older server: the others get the loaded one's context.
        let v = json!({"data": [
            {"id": "a", "owned_by": "spark", "meta": {"n_ctx": 8192}},
            {"id": "b", "owned_by": "spark"}
        ]});
        let m = parse_models(&v).unwrap();
        assert!(m.loaded && m.list[1].1 == Some(8192));
        // Nothing loaded: pi's own default is used.
        let v = json!({"data": [{"id": "b", "owned_by": "spark"}]});
        let m = parse_models(&v).unwrap();
        assert!(!m.loaded && m.list.len() == 1);
        assert_eq!(provider("http://x", &m, None).model, None);
        assert_eq!(
            parse_models(&json!({"data": [{"id": "x", "owned_by": "vllm"}]})),
            None
        );
    }

    #[test]
    fn the_key_stays_out_of_the_settings() {
        let m = Models {
            list: vec![("a".into(), Some(8192)), ("b".into(), None)],
            loaded: true,
        };
        let p = provider("http://pc:8080", &m, Some("s3cret"));
        assert_eq!(p.model.as_deref(), Some("a"));
        assert_eq!(p.settings["baseUrl"], "http://pc:8080/v1");
        assert_eq!(p.settings["models"][0]["contextWindow"], 8192);
        assert!(!p.settings.to_string().contains("s3cret"));
        assert_eq!(p.env[KEY_ENV], "s3cret");
        let p = provider("http://pc:8080", &m, None);
        assert!(p.env.is_empty() && p.settings["apiKey"] == "none");
    }
}
