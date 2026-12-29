//! Zero-dependency strict JSON parsing and stable serialization.
//!
//! - Strings support all standard escapes and `\uXXXX` (including UTF-16 surrogate pair merging, rejecting lone surrogates),
//!   and reject unescaped control characters (`< 0x20`).
//! - Numbers follow RFC 8259 strictly (rejecting leading zeros, `NaN`, `inf`, overflow to infinity, trailing decimal points, etc.).
//! - Container nesting depth limit is 64 (exceeding it returns `Err`; recursion frames are bounded, so no stack overflow).
//! - No non-whitespace trailing characters are allowed after parsing; object keys use `BTreeMap` so serialized output order is stable.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

pub const MAX_DEPTH: usize = 64;

#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(map) => map.get(key),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) => Some(*n),
            _ => None,
        }
    }

    /// Convert a JSON number to `u64`. The upper bound is exclusive `2^64`
    /// because `u64::MAX as f64` rounds up to `2^64`; checking against that
    /// rounded value would accept `18446744073709551615` and overflow on cast.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            JsonValue::Number(n)
                if *n >= 0.0 && *n < 18446744073709551616.0 && (*n as u64) as f64 == *n =>
            {
                Some(*n as u64)
            }
            _ => None,
        }
    }

    /// Convert a JSON number to `i64` with an exclusive `2^63` upper bound for
    /// the same rounding reason as [`JsonValue::as_u64`].
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonValue::Number(n)
                if *n >= -9223372036854775808.0
                    && *n < 9223372036854775808.0
                    && (*n as i64) as f64 == *n =>
            {
                Some(*n as i64)
            }
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            JsonValue::Object(map) => Some(map),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, JsonValue::Null)
    }

    pub fn object(entries: Vec<(&str, JsonValue)>) -> Self {
        let mut map = BTreeMap::new();
        for (k, v) in entries {
            map.insert(k.to_string(), v);
        }
        JsonValue::Object(map)
    }
}

impl From<&str> for JsonValue {
    fn from(s: &str) -> Self {
        JsonValue::String(s.to_string())
    }
}

impl From<String> for JsonValue {
    fn from(s: String) -> Self {
        JsonValue::String(s)
    }
}

impl From<bool> for JsonValue {
    fn from(b: bool) -> Self {
        JsonValue::Bool(b)
    }
}

impl From<i32> for JsonValue {
    fn from(n: i32) -> Self {
        JsonValue::Number(n as f64)
    }
}

impl From<u32> for JsonValue {
    fn from(n: u32) -> Self {
        JsonValue::Number(n as f64)
    }
}

impl From<u64> for JsonValue {
    fn from(n: u64) -> Self {
        JsonValue::Number(n as f64)
    }
}

impl From<usize> for JsonValue {
    fn from(n: usize) -> Self {
        JsonValue::Number(n as f64)
    }
}

impl From<i64> for JsonValue {
    fn from(n: i64) -> Self {
        JsonValue::Number(n as f64)
    }
}

impl From<f64> for JsonValue {
    fn from(n: f64) -> Self {
        JsonValue::Number(n)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JsonError {
    UnexpectedEnd,
    UnexpectedToken { pos: usize, byte: u8 },
    InvalidEscape { pos: usize },
    InvalidUnicodeEscape { pos: usize },
    RawControlChar { pos: usize },
    InvalidNumber { pos: usize },
    DuplicateKey { pos: usize },
    TrailingCharacters { pos: usize },
    DepthExceeded,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JsonError::UnexpectedEnd => write!(f, "unexpected end of JSON input"),
            JsonError::UnexpectedToken { pos, byte } => {
                write!(f, "unexpected byte 0x{:02x} at {}", byte, pos)
            }
            JsonError::InvalidEscape { pos } => write!(f, "invalid escape at {}", pos),
            JsonError::InvalidUnicodeEscape { pos } => {
                write!(f, "invalid unicode escape at {}", pos)
            }
            JsonError::RawControlChar { pos } => {
                write!(f, "unescaped control character at {}", pos)
            }
            JsonError::InvalidNumber { pos } => write!(f, "invalid number at {}", pos),
            JsonError::DuplicateKey { pos } => write!(f, "duplicate object key at {}", pos),
            JsonError::TrailingCharacters { pos } => {
                write!(f, "trailing characters at {}", pos)
            }
            JsonError::DepthExceeded => write!(f, "JSON nesting depth exceeds {}", MAX_DEPTH),
        }
    }
}

pub fn parse(input: &str) -> Result<JsonValue, JsonError> {
    let mut p = Parser {
        src: input.as_bytes(),
        pos: 0,
    };
    p.skip_ws();
    let v = p.parse_value(0)?;
    p.skip_ws();
    if p.pos != p.src.len() {
        return Err(JsonError::TrailingCharacters { pos: p.pos });
    }
    Ok(v)
}

pub fn parse_bytes(input: &[u8]) -> Result<JsonValue, JsonError> {
    match core::str::from_utf8(input) {
        Ok(s) => parse(s),
        Err(e) => Err(JsonError::UnexpectedToken {
            pos: e.valid_up_to(),
            byte: input.get(e.valid_up_to()).copied().unwrap_or(0),
        }),
    }
}

struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, containers: usize) -> Result<JsonValue, JsonError> {
        match self.peek() {
            None => Err(JsonError::UnexpectedEnd),
            Some(b'{') => {
                if containers >= MAX_DEPTH {
                    return Err(JsonError::DepthExceeded);
                }
                self.pos += 1;
                self.parse_object(containers + 1)
            }
            Some(b'[') => {
                if containers >= MAX_DEPTH {
                    return Err(JsonError::DepthExceeded);
                }
                self.pos += 1;
                self.parse_array(containers + 1)
            }
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b't') => {
                self.expect_lit(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.expect_lit(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'n') => {
                self.expect_lit(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b'-') => self.parse_number().map(JsonValue::Number),
            Some(b'0'..=b'9') => self.parse_number().map(JsonValue::Number),
            Some(b) => Err(JsonError::UnexpectedToken {
                pos: self.pos,
                byte: b,
            }),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), JsonError> {
        if self.src.len() - self.pos < lit.len() {
            return Err(JsonError::UnexpectedEnd);
        }
        if &self.src[self.pos..self.pos + lit.len()] != lit {
            return Err(JsonError::UnexpectedToken {
                pos: self.pos,
                byte: self.src[self.pos],
            });
        }
        self.pos += lit.len();
        Ok(())
    }

    fn parse_object(&mut self, containers: usize) -> Result<JsonValue, JsonError> {
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek().is_none() {
                return Err(JsonError::UnexpectedEnd);
            }
            if self.peek() != Some(b'"') {
                return Err(JsonError::UnexpectedToken {
                    pos: self.pos,
                    byte: self.peek().unwrap_or(0),
                });
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return if self.peek().is_none() {
                    Err(JsonError::UnexpectedEnd)
                } else {
                    Err(JsonError::UnexpectedToken {
                        pos: self.pos,
                        byte: self.peek().unwrap_or(0),
                    })
                };
            }
            self.pos += 1;
            self.skip_ws();
            let val = self.parse_value(containers)?;
            if map.contains_key(&key) {
                return Err(JsonError::DuplicateKey { pos: self.pos });
            }
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                Some(b) => {
                    return Err(JsonError::UnexpectedToken {
                        pos: self.pos,
                        byte: b,
                    })
                }
                None => return Err(JsonError::UnexpectedEnd),
            }
        }
    }

    fn parse_array(&mut self, containers: usize) -> Result<JsonValue, JsonError> {
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            self.skip_ws();
            let val = self.parse_value(containers)?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                Some(b) => {
                    return Err(JsonError::UnexpectedToken {
                        pos: self.pos,
                        byte: b,
                    })
                }
                None => return Err(JsonError::UnexpectedEnd),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        if self.src.len() - self.pos < 4 {
            return Err(JsonError::InvalidUnicodeEscape { pos: self.pos });
        }
        let mut val: u16 = 0;
        for _ in 0..4 {
            let b = self.src[self.pos];
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(JsonError::InvalidUnicodeEscape { pos: self.pos }),
            };
            val = (val << 4) | d;
            self.pos += 1;
        }
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.pos += 1; // opening quote
        let mut out = String::new();
        loop {
            let b = match self.peek() {
                Some(b) => b,
                None => return Err(JsonError::UnexpectedEnd),
            };
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = match self.peek() {
                        Some(e) => e,
                        None => return Err(JsonError::UnexpectedEnd),
                    };
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.parse_hex4()?;
                            let code = if (0xD800..=0xDBFF).contains(&hi) {
                                if self.peek() != Some(b'\\')
                                    || self.src.get(self.pos + 1).copied() != Some(b'u')
                                {
                                    return Err(JsonError::InvalidUnicodeEscape { pos: self.pos });
                                }
                                self.pos += 2;
                                let lo = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err(JsonError::InvalidUnicodeEscape { pos: self.pos });
                                }
                                0x10000 + (((hi as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00))
                            } else if (0xDC00..=0xDFFF).contains(&hi) {
                                return Err(JsonError::InvalidUnicodeEscape { pos: self.pos });
                            } else {
                                hi as u32
                            };
                            match char::from_u32(code) {
                                Some(c) => out.push(c),
                                None => {
                                    return Err(JsonError::InvalidUnicodeEscape { pos: self.pos })
                                }
                            }
                        }
                        _ => {
                            return Err(JsonError::InvalidEscape {
                                pos: self.pos.saturating_sub(1),
                            })
                        }
                    }
                }
                0x00..=0x1F => return Err(JsonError::RawControlChar { pos: self.pos }),
                0x20..=0x7F => {
                    out.push(b as char);
                    self.pos += 1;
                }
                _ => {
                    // Determine the code point byte count (2/3/4) from the first UTF-8 byte and validate only that fixed-size slice, avoiding O(n²) from from_utf8 scanning the remaining input each time
                    let width = match b {
                        0xC2..=0xDF => 2,
                        0xE0..=0xEF => 3,
                        0xF0..=0xF4 => 4,
                        _ => return Err(JsonError::InvalidEscape { pos: self.pos }),
                    };
                    if self.src.len() - self.pos < width {
                        return Err(JsonError::UnexpectedEnd);
                    }
                    let slice = &self.src[self.pos..self.pos + width];
                    let s = core::str::from_utf8(slice)
                        .map_err(|_| JsonError::InvalidEscape { pos: self.pos })?;
                    out.push_str(s);
                    self.pos += width;
                }
            }
        }
    }

    fn parse_number(&mut self) -> Result<f64, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(JsonError::InvalidNumber { pos: self.pos });
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(JsonError::InvalidNumber { pos: start }),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(JsonError::InvalidNumber { pos: self.pos });
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(JsonError::InvalidNumber { pos: self.pos });
            }
        }
        let slice = &self.src[start..self.pos];
        let text =
            core::str::from_utf8(slice).map_err(|_| JsonError::InvalidNumber { pos: start })?;
        match text.parse::<f64>() {
            Ok(n) if n.is_finite() => Ok(n),
            _ => Err(JsonError::InvalidNumber { pos: start }),
        }
    }
}

/// Escape JSON string contents (without the outer double quotes).
pub fn escape_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let v = c as u32;
                out.push_str("\\u00");
                out.push(hex_digit(((v >> 4) & 0xF) as u8));
                out.push(hex_digit((v & 0xF) as u8));
            }
            c => out.push(c),
        }
    }
    out
}

fn hex_digit(d: u8) -> char {
    match d {
        0..=9 => (b'0' + d) as char,
        _ => (b'a' + (d - 10)) as char,
    }
}

/// Return a JSON string literal with outer double quotes and escaping applied.
pub fn quote_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    out.push_str(&escape_string(s));
    out.push('"');
    out
}

/// Stable JSON serialization (keys sorted, no extra whitespace).
pub fn to_string(value: &JsonValue) -> String {
    let mut out = String::new();
    write_value(value, &mut out);
    out
}

fn write_value(value: &JsonValue, out: &mut String) {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Number(n) => {
            if !n.is_finite() {
                out.push_str("null");
            } else if *n >= i64::MIN as f64 && *n <= i64::MAX as f64 && (*n as i64) as f64 == *n {
                out.push_str(&(*n as i64).to_string());
            } else {
                out.push_str(&n.to_string());
            }
        }
        JsonValue::String(s) => {
            out.push_str(&quote_string(s));
        }
        JsonValue::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(item, out);
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&quote_string(k));
                out.push(':');
                write_value(v, out);
            }
            out.push('}');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    #[test]
    fn strict_numbers() {
        assert!(parse("0").is_ok());
        assert!(parse("-0").is_ok());
        assert!(parse("12.5e-2").is_ok());
        for bad in [
            "01", "-01", "+1", ".5", "1.", "1e", "1e+", "NaN", "inf", "-inf", "1e999", "--1",
        ] {
            assert!(parse(bad).is_err(), "should reject {}", bad);
        }
    }

    #[test]
    fn strings_surrogates_and_controls() {
        let v = parse(r#""a\"b\\c\/d\b\f\n\r\t\u20AC\uD83D\uDE00""#).unwrap();
        assert_eq!(v.as_str().unwrap(), "a\"b\\c/d\u{0008}\u{000C}\n\r\t€😀");
        assert!(parse(r#""\uD83D""#).is_err()); // lone high surrogate
        assert!(parse(r#""\uD83Dx""#).is_err());
        assert!(parse(r#""\uD83D\u0041""#).is_err()); // non-low second
        assert!(parse(r#""\uDE00""#).is_err()); // lone low surrogate
        assert!(parse("\"raw\nnewline\"").is_err());
        assert!(parse("\"tab\there\"").is_err());
        assert!(parse(r#""\x41""#).is_err());
    }

    #[test]
    fn depth_limit_and_trailing_garbage() {
        let ok64 = format!("{}1{}", "[".repeat(64), "]".repeat(64));
        assert!(parse(&ok64).is_ok());
        let bad65 = format!("{}1{}", "[".repeat(65), "]".repeat(65));
        assert!(parse(&bad65).is_err());
        let bomb = "[".repeat(100_000);
        assert!(parse(&bomb).is_err());
        assert!(parse("true false").is_err());
        assert!(parse("{} trailing").is_err());
        assert!(parse("").is_err());
        assert!(parse("[1,]").is_err());
        assert!(parse("{\"a\":1,}").is_err());
    }

    #[test]
    fn roundtrip_and_escaping() {
        let src = r#"{"b":[true,false,null,-12.25],"a":"x\"y\n\u0001"}"#;
        let v = parse(src).unwrap();
        let s = to_string(&v);
        assert_eq!(
            s,
            "{\"a\":\"x\\\"y\\n\\u0001\",\"b\":[true,false,null,-12.25]}"
        );
        let v2 = parse(&s).unwrap();
        assert_eq!(v, v2);
        assert_eq!(to_string(&parse("0.2").unwrap()), "0.2");
        assert_eq!(to_string(&parse("30000").unwrap()), "30000");
    }
}
