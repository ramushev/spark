//! Requests of the Windows sandbox to the model server. An AppContainer cannot reach the machine's own addresses, so
//! a helper inside listens on the container's loopback and passes each request through a named pipe to pibox, which
//! sends it on. Only the model API passes: `/v1/`.

use std::io::{self, Read, Write};
use std::net::TcpStream;

const MAX_HEAD: usize = 64 << 10;
const MAX_BODY: usize = 256 << 20;

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}

/// One HTTP/1.1 request: the head without its empty line, and the body.
#[derive(Debug, PartialEq)]
pub struct Request {
    head: String,
    body: Vec<u8>,
}

impl Request {
    /// None: the other side closed without asking anything.
    pub fn read(from: &mut impl Read) -> io::Result<Option<Self>> {
        let (mut data, mut part) = (Vec::new(), [0u8; 8192]);
        let end = loop {
            if let Some(i) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                break i;
            }
            if data.len() > MAX_HEAD {
                return Err(bad("the request's head is too long"));
            }
            match from.read(&mut part)? {
                0 if data.is_empty() => return Ok(None),
                0 => return Err(bad("the request ended early")),
                n => data.extend_from_slice(&part[..n]),
            }
        };
        let mut body = data.split_off(end + 4);
        data.truncate(end);
        let head = String::from_utf8(data).map_err(|_| bad("the head is not UTF-8"))?;
        if head.split("\r\n").any(|l| l.contains(['\r', '\n'])) {
            return Err(bad("a line of the head is malformed"));
        }
        let mut length = None;
        for (name, value) in headers(&head) {
            if name.eq_ignore_ascii_case("transfer-encoding") {
                return Err(bad("chunked requests are not supported"));
            }
            if name.eq_ignore_ascii_case("content-length") {
                let n: usize = value.parse().map_err(|_| bad("bad Content-Length"))?;
                if length.replace(n).is_some() || n > MAX_BODY {
                    return Err(bad("bad Content-Length"));
                }
            }
        }
        let length = length.unwrap_or(0);
        if body.len() > length {
            return Err(bad("more than one request at once"));
        }
        let missing = (length - body.len()) as u64;
        if from.take(missing).read_to_end(&mut body)? as u64 != missing {
            return Err(bad("the request ended early"));
        }
        Ok(Some(Self { head, body }))
    }

    pub fn write(&self, to: &mut impl Write) -> io::Result<()> {
        to.write_all(self.head.as_bytes())?;
        to.write_all(b"\r\n\r\n")?;
        to.write_all(&self.body)?;
        to.flush()
    }

    /// The request as it goes to the server `host`, or None when it is not for the model API.
    fn for_server(&self, host: &str) -> Option<Self> {
        let (line, _) = self.head.split_once("\r\n").unwrap_or((&self.head, ""));
        let mut words = line.split(' ');
        let (_, path, version) = (words.next()?, words.next()?, words.next()?);
        let plain = |c: char| c.is_ascii_alphanumeric() || "/-_.~?=&:%".contains(c);
        let route = path.split('?').next()?;
        if words.next().is_some()
            || version != "HTTP/1.1"
            || !path.starts_with("/v1/")
            || !path.chars().all(plain)
            || route.contains("..")
            || route.contains("//")
            || route.to_ascii_lowercase().contains("%2")
        {
            return None;
        }
        let mut head = line.to_string();
        for (name, value) in headers(&self.head) {
            if !["host", "connection"].contains(&name.to_ascii_lowercase().as_str()) {
                head += &format!("\r\n{name}: {value}");
            }
        }
        head += &format!("\r\nHost: {host}\r\nConnection: close");
        Some(Self {
            head,
            body: self.body.clone(),
        })
    }
}

fn headers(head: &str) -> impl Iterator<Item = (&str, &str)> {
    head.split("\r\n")
        .skip(1)
        .filter_map(|l| l.split_once(':'))
        .map(|(n, v)| (n.trim(), v.trim()))
}

fn answer(to: &mut impl Write, status: &str, message: &str) -> io::Result<()> {
    let body = format!("{{\"error\":{{\"message\":\"{message}\"}}}}");
    write!(
        to,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    to.flush()
}

/// Copies as the data arrives, for streamed answers.
pub fn pump(from: &mut impl Read, to: &mut impl Write) -> io::Result<()> {
    let mut part = [0u8; 16384];
    loop {
        match from.read(&mut part)? {
            0 => return Ok(()),
            n => {
                to.write_all(&part[..n])?;
                to.flush()?;
            }
        }
    }
}

/// Outside the sandbox: takes one request from it and sends the server's answer back. `host` is `name:port`.
pub fn serve(sandbox: &mut (impl Read + Write), host: &str) -> io::Result<()> {
    let request = match Request::read(sandbox) {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err(e) => return answer(sandbox, "400 Bad Request", &e.to_string()),
    };
    let Some(request) = request.for_server(host) else {
        return answer(
            sandbox,
            "403 Forbidden",
            "the sandbox reaches only /v1/ of this server",
        );
    };
    let mut server = match TcpStream::connect(host) {
        Ok(s) => s,
        Err(_) => {
            return answer(
                sandbox,
                "502 Bad Gateway",
                "the Spark server does not answer",
            );
        }
    };
    request.write(&mut server)?;
    pump(&mut server, sandbox)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    fn read(text: &str) -> io::Result<Option<Request>> {
        Request::read(&mut text.as_bytes())
    }

    #[test]
    fn requests() {
        let r = read("POST /v1/x HTTP/1.1\r\nHost: a\r\nContent-Length: 2\r\n\r\nhi")
            .unwrap()
            .unwrap();
        assert_eq!(r.body, b"hi");
        let s = r.for_server("pc:80").unwrap();
        assert_eq!(
            s.head,
            "POST /v1/x HTTP/1.1\r\nContent-Length: 2\r\nHost: pc:80\r\nConnection: close"
        );
        assert_eq!(read("").unwrap(), None);
        for bad in [
            "GET /v1/x HTTP/1.1\r\n",
            "GET /v1/x HTTP/1.1\r\nA: b\nHost: c\r\n\r\n",
            "POST /v1/x HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nab",
            "POST /v1/x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
            "POST /v1/x HTTP/1.1\r\nContent-Length: 9\r\n\r\nab",
            "GET /v1/x HTTP/1.1\r\n\r\nGET /api/mcp HTTP/1.1\r\n\r\n",
        ] {
            assert!(read(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn only_the_model_api_passes() {
        let ok = |path: &str| {
            let r = read(&format!("GET {path} HTTP/1.1\r\n\r\n"));
            r.unwrap().unwrap().for_server("h:1").is_some()
        };
        assert!(ok("/v1/models") && ok("/v1/models?a=b%20c"));
        for path in [
            "/",
            "/api/mcp",
            "/v1",
            "/v1/../api/mcp",
            "/v1/%2e%2e/api/mcp",
            "/v1/..%2Fapi",
            "/v1//api",
            "/v1/\\api",
            "http://other/v1/models",
        ] {
            assert!(!ok(path), "{path}");
        }
    }

    #[test]
    fn a_request_goes_through() {
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let host = server.local_addr().unwrap().to_string();
        let t = std::thread::spawn(move || {
            let (mut c, _) = server.accept().unwrap();
            let r = Request::read(&mut c).unwrap().unwrap();
            c.write_all(b"HTTP/1.1 200 OK\r\n\r\n").unwrap();
            c.write_all(&r.body).unwrap();
        });
        struct Pipe(io::Cursor<Vec<u8>>, Vec<u8>);
        impl Read for Pipe {
            fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
                self.0.read(b)
            }
        }
        impl Write for Pipe {
            fn write(&mut self, b: &[u8]) -> io::Result<usize> {
                self.1.write(b)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let ask = |text: &str| Pipe(io::Cursor::new(text.into()), vec![]);
        let mut p = ask("POST /v1/x HTTP/1.1\r\nContent-Length: 2\r\n\r\nhi");
        serve(&mut p, &host).unwrap();
        t.join().unwrap();
        assert_eq!(p.1, b"HTTP/1.1 200 OK\r\n\r\nhi");
        let mut p = ask("GET /api/stats HTTP/1.1\r\n\r\n");
        serve(&mut p, &host).unwrap();
        assert!(p.1.starts_with(b"HTTP/1.1 403"));
    }
}
