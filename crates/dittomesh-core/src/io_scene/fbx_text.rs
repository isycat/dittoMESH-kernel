//! The text form of FBX, read into and written from the same nodes as the binary form.

use std::fmt::Write as _;

use super::{FbxNode, FbxProp};

const DEEPEST: usize = 64;

struct Reader<'a> {
    text: &'a str,
    at: usize,
}

impl<'a> Reader<'a> {
    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.at).copied()
    }

    /// Goes on to the next thing that is no space or comment.
    fn skip(&mut self) {
        while let Some(b) = self.peek() {
            if b == b';' {
                self.at += self.text[self.at..].find('\n').unwrap_or(self.text.len() - self.at);
            } else if b.is_ascii_whitespace() {
                self.at += 1;
            } else {
                break;
            }
        }
    }

    fn take_while(&mut self, belongs: impl Fn(u8) -> bool) -> &'a str {
        let start = self.at;
        while self.peek().is_some_and(&belongs) {
            self.at += 1;
        }
        &self.text[start..self.at]
    }

    fn string(&mut self) -> Result<String, String> {
        self.at += 1;
        let length = self.text[self.at..].find('"').ok_or("unterminated FBX string")?;
        let raw = &self.text[self.at..self.at + length];
        self.at += length + 1;
        if raw.contains('&') {
            Ok(raw.replace("&quot;", "\"").replace("&cr;", "\r").replace("&lf;", "\n"))
        } else {
            Ok(raw.to_owned())
        }
    }

    /// `*6 { a: 1,2,3,4,5,6 }`
    fn array(&mut self) -> Result<FbxProp, String> {
        self.at += 1;
        let expected = self.take_while(|b| b.is_ascii_digit()).parse::<usize>().unwrap_or(0).min(1 << 24);
        self.skip();
        if self.peek() != Some(b'{') {
            return Err("FBX array without values".into());
        }
        let end = self.at + self.text[self.at..].find('}').ok_or("unterminated FBX array")?;
        let body = &self.text[self.at + 1..end];
        self.at = end + 1;
        let values = body.split_once(':').map_or("", |(_, values)| values);
        let parse_slice = |s: &str, cap: usize| -> Result<Vec<f64>, String> {
            let bytes = s.as_bytes();
            let n = bytes.len();
            let mut out = Vec::with_capacity(cap);
            let mut i = 0;
            while i < n {
                while i < n && (bytes[i] == b',' || bytes[i].is_ascii_whitespace()) {
                    i += 1;
                }
                let start = i;
                while i < n && bytes[i] != b',' && !bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i > start {
                    let v = &s[start..i];
                    out.push(v.parse::<f64>().map_err(|_| format!("'{v}' is no number"))?);
                }
            }
            Ok(out)
        };
        if values.len() < 65_536 {
            return Ok(FbxProp::ArrF64(parse_slice(values, expected)?));
        }
        let bytes = values.as_bytes();
        let n = bytes.len();
        let chunks = (n / 32_768).clamp(1, 32);
        let step = n / chunks;
        let mut ranges = Vec::with_capacity(chunks);
        let mut start = 0usize;
        for k in 1..chunks {
            let mut cut = (k * step).max(start);
            while cut < n && bytes[cut] != b',' && !bytes[cut].is_ascii_whitespace() {
                cut += 1;
            }
            if cut > start && cut < n {
                ranges.push((start, cut));
                start = cut;
            }
        }
        if start < n {
            ranges.push((start, n));
        }
        if ranges.len() <= 1 {
            return Ok(FbxProp::ArrF64(parse_slice(values, expected)?));
        }
        let mut parts: Vec<Result<Vec<f64>, String>> = (0..ranges.len()).map(|_| Ok(Vec::new())).collect();
        let ptr = parts.as_mut_ptr() as usize;
        let per_cap = expected / ranges.len();
        crate::pool::parallel_for(ranges.len(), 1, |beg, end| unsafe {
            let base = ptr as *mut Result<Vec<f64>, String>;
            for idx in beg..end {
                let (a, b) = ranges[idx];
                *base.add(idx) = parse_slice(&values[a..b], per_cap);
            }
        });
        let mut out = Vec::with_capacity(expected);
        for part in parts {
            out.extend_from_slice(&part?);
        }
        Ok(FbxProp::ArrF64(out))
    }

    fn prop(&mut self) -> Result<Option<FbxProp>, String> {
        Ok(match self.peek() {
            Some(b'"') => Some(FbxProp::Str(self.string()?)),
            Some(b'*') => Some(self.array()?),
            Some(b) if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'+' | b'.') => {
                let word = self.take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'+' | b'.' | b'_' | b'#'));
                let whole = word.parse::<i64>().ok().map(FbxProp::I64);
                Some(whole.or_else(|| word.parse().ok().map(FbxProp::F64)).unwrap_or(FbxProp::Other))
            }
            _ => None,
        })
    }

    /// The nodes up to the end of the block that this is in.
    fn nodes(&mut self, depth: usize) -> Result<Vec<FbxNode>, String> {
        if depth > DEEPEST {
            return Err("FBX nesting depth exceeded".into());
        }
        let mut nodes = Vec::new();
        loop {
            self.skip();
            match self.peek() {
                None => return if depth == 0 { Ok(nodes) } else { Err("unexpected end of FBX file".into()) },
                Some(b'}') => {
                    self.at += 1;
                    return Ok(nodes);
                }
                _ => nodes.push(self.node(depth)?),
            }
        }
    }

    fn node(&mut self, depth: usize) -> Result<FbxNode, String> {
        let name = self.take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'|')).to_string();
        self.skip();
        if name.is_empty() || self.peek() != Some(b':') {
            return Err(format!("no FBX file, or a damaged one, at byte {}", self.at));
        }
        self.at += 1;
        let mut props = Vec::new();
        loop {
            // A value is on the line of the name, or after a comma.
            if props.is_empty() {
                self.take_while(|b| matches!(b, b' ' | b'\t'));
            } else {
                self.skip();
            }
            let Some(prop) = self.prop()? else { break };
            props.push(prop);
            let end_of_value = self.at;
            self.skip();
            if self.peek() != Some(b',') {
                self.at = end_of_value;
                break;
            }
            self.at += 1;
        }
        self.take_while(|b| matches!(b, b' ' | b'\t'));
        let children = if self.peek() == Some(b'{') {
            self.at += 1;
            self.nodes(depth + 1)?
        } else {
            Vec::new()
        };
        Ok(FbxNode { name, props, children })
    }
}

pub(super) fn read(text: &str) -> Result<Vec<FbxNode>, String> {
    let mut roots = Reader { text: text.trim_start_matches('\u{feff}'), at: 0 }.nodes(0)?;
    // Text files name objects as `Model::Wheel`, binary ones as `Wheel` and `Model`.
    for objects in roots.iter_mut().filter(|n| n.name == "Objects") {
        for object in &mut objects.children {
            if let Some(FbxProp::Str(name)) = object.props.get_mut(1)
                && let Some((class, own)) = name.split_once("::")
            {
                *name = format!("{own}\0\x01{class}");
            }
        }
    }
    Ok(roots)
}

pub(super) fn write(roots: &[FbxNode]) -> String {
    let mut out = String::from("; FBX 7.4.0 project file\n; Written by dittoMESH\n\n");
    for node in roots {
        write_node(&mut out, node, 0);
    }
    out
}

const TABS: &str = "\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t";

fn push_indent(out: &mut String, depth: usize) {
    if depth <= TABS.len() {
        out.push_str(&TABS[..depth]);
    } else {
        for _ in 0..depth {
            out.push('\t');
        }
    }
}

fn push_escaped_str(out: &mut String, s: &str) {
    if !s.bytes().any(|b| matches!(b, b'"' | b'\r' | b'\n')) {
        out.push_str(s);
        return;
    }
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("&quot;"),
            '\r' => out.push_str("&cr;"),
            '\n' => out.push_str("&lf;"),
            _ => out.push(ch),
        }
    }
}

fn write_node(out: &mut String, node: &FbxNode, depth: usize) {
    push_indent(out, depth);
    out.push_str(&node.name);
    out.push_str(": ");
    for (i, prop) in node.props.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = match prop {
            FbxProp::Bool(v) => out.write_char(if *v { 'T' } else { 'F' }),
            FbxProp::I32(v) => write!(out, "{v}"),
            FbxProp::I64(v) => write!(out, "{v}"),
            FbxProp::F64(v) => write!(out, "{v}"),
            FbxProp::Str(s) => {
                out.push('"');
                if let Some((own, class)) = s.split_once("\0\x01") {
                    push_escaped_str(out, class);
                    out.push_str("::");
                    push_escaped_str(out, own);
                } else {
                    push_escaped_str(out, s);
                }
                out.push('"');
                Ok(())
            }
            FbxProp::ArrF64(values) => write_array(out, depth, values),
            FbxProp::ArrF32(values) => write_array(out, depth, values),
            FbxProp::ArrI32(values) => write_array(out, depth, values),
            FbxProp::ArrI64(values) => write_array(out, depth, values),
            FbxProp::Raw(_) | FbxProp::Other => {
                out.push_str("\"\"");
                Ok(())
            }
        };
    }
    if !node.children.is_empty() || node.props.is_empty() {
        out.push_str(" {\n");
        for child in &node.children {
            write_node(out, child, depth + 1);
        }
        push_indent(out, depth);
        out.push('}');
    }
    out.push('\n');
}

fn write_array<T: std::fmt::Display + Sync>(out: &mut String, depth: usize, values: &[T]) -> std::fmt::Result {
    out.reserve(values.len().saturating_mul(10) + depth * 2 + 16);
    write!(out, "*{} {{\n", values.len())?;
    push_indent(out, depth + 1);
    out.push_str("a: ");
    if values.len() >= 16_384 {
        // Chunk in multiples of 32 so `i & 31 == 0` line wrapping matches sequential output byte-for-byte.
        let groups = values.len().div_ceil(32);
        let bytes = crate::pool::map_parts(groups, 256, |range| {
            let beg = range.start * 32;
            let end = (range.end * 32).min(values.len());
            let mut buf = String::with_capacity((end - beg) * 10);
            for (offset, value) in values[beg..end].iter().enumerate() {
                let i = beg + offset;
                if i > 0 {
                    if i & 31 == 0 {
                        buf.push_str(",\n");
                    } else {
                        buf.push(',');
                    }
                }
                let _ = write!(buf, "{value}");
            }
            buf.into_bytes()
        });
        // SAFETY: every chunk was written into a valid UTF-8 `String` and concatenated in order.
        out.push_str(unsafe { std::str::from_utf8_unchecked(&bytes) });
    } else {
        for (i, value) in values.iter().enumerate() {
            // Some readers have a limit on the length of a line.
            if i > 0 {
                if i & 31 == 0 {
                    out.push_str(",\n");
                } else {
                    out.push(',');
                }
            }
            write!(out, "{value}")?;
        }
    }
    out.push('\n');
    push_indent(out, depth);
    out.push('}');
    Ok(())
}
