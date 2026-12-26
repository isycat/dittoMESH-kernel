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
        Ok(raw.replace("&quot;", "\"").replace("&cr;", "\r").replace("&lf;", "\n"))
    }

    /// `*6 { a: 1,2,3,4,5,6 }`
    fn array(&mut self) -> Result<FbxProp, String> {
        self.at += 1;
        self.take_while(|b| b.is_ascii_digit());
        self.skip();
        if self.peek() != Some(b'{') {
            return Err("FBX array without values".into());
        }
        let end = self.at + self.text[self.at..].find('}').ok_or("unterminated FBX array")?;
        let body = &self.text[self.at + 1..end];
        self.at = end + 1;
        let values = body.split_once(':').map_or("", |(_, values)| values);
        let values = values.split(|c: char| c == ',' || c.is_whitespace()).filter(|v| !v.is_empty());
        values.map(|v| v.parse::<f64>().map_err(|_| format!("'{v}' is no number"))).collect::<Result<_, _>>().map(FbxProp::ArrF64)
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

fn write_node(out: &mut String, node: &FbxNode, depth: usize) {
    let indent = "\t".repeat(depth);
    let _ = write!(out, "{indent}{}: ", node.name);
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
                let named = s.split_once("\0\x01").map_or_else(|| s.clone(), |(own, class)| format!("{class}::{own}"));
                write!(out, "\"{}\"", named.replace('"', "&quot;").replace('\r', "&cr;").replace('\n', "&lf;"))
            }
            FbxProp::ArrF64(values) => write_array(out, &indent, values),
            FbxProp::ArrF32(values) => write_array(out, &indent, values),
            FbxProp::ArrI32(values) => write_array(out, &indent, values),
            FbxProp::ArrI64(values) => write_array(out, &indent, values),
            FbxProp::Raw(_) | FbxProp::Other => write!(out, "\"\""),
        };
    }
    if !node.children.is_empty() || node.props.is_empty() {
        out.push_str(" {\n");
        for child in &node.children {
            write_node(out, child, depth + 1);
        }
        let _ = write!(out, "{indent}}}");
    }
    out.push('\n');
}

fn write_array<T: std::fmt::Display>(out: &mut String, indent: &str, values: &[T]) -> std::fmt::Result {
    write!(out, "*{} {{\n{indent}\ta: ", values.len())?;
    for (i, value) in values.iter().enumerate() {
        // Some readers have a limit on the length of a line.
        let gap = if i == 0 { "" } else if i % 32 == 0 { ",\n" } else { "," };
        write!(out, "{gap}{value}")?;
    }
    write!(out, "\n{indent}}}")
}
