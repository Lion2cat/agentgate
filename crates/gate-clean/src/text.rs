//! Pure text transforms. All functions are deterministic.

use std::collections::HashMap;

/// Marker prefix so models (and humans) know the gateway edited something.
pub const MARK: &str = "[agentgate:";

/// L0 lossless clean: ANSI escapes, control chars, carriage-return frames,
/// trailing whitespace, runs of blank lines, runs of identical lines.
pub fn lossless(input: &str) -> String {
    if input.is_empty() {
        return String::new();
    }
    let had_trailing_nl = input.ends_with('\n');
    let no_ansi = strip_ansi(input);
    let body = no_ansi.strip_suffix('\n').unwrap_or(&no_ansi);
    let mut out = String::with_capacity(no_ansi.len());
    let mut prev: Option<String> = None;
    let mut repeat = 0usize;
    let mut blank_run = 0usize;

    let flush = |out: &mut String, prev: &Option<String>, repeat: usize| {
        if let Some(p) = prev {
            out.push_str(p);
            if repeat >= 2 {
                // Line appeared repeat+1 times in a row.
                out.push_str(&format!(" [x{}]", repeat + 1));
            } else if repeat == 1 {
                out.push('\n');
                out.push_str(p);
            }
            out.push('\n');
        }
    };

    for raw in body.split('\n') {
        let line = collapse_cr(raw);
        let line = line.trim_end();
        if line.is_empty() {
            blank_run += 1;
            if blank_run > 1 {
                continue;
            }
        } else {
            blank_run = 0;
        }
        match &prev {
            Some(p) if p == line && !line.is_empty() => repeat += 1,
            _ => {
                flush(&mut out, &prev, repeat);
                prev = Some(line.to_string());
                repeat = 0;
            }
        }
    }
    flush(&mut out, &prev, repeat);
    if !had_trailing_nl && out.ends_with('\n') {
        out.pop();
    }
    if out.trim().is_empty() && !input.trim().is_empty() {
        // Never turn a non-empty result into an empty one (APIs reject it).
        return "(output contained only terminal control sequences)".to_string();
    }
    out
}

/// Remove ANSI/VT escape sequences and stray control characters.
pub fn strip_ansi(s: &str) -> String {
    if !s.bytes().any(|b| b == 0x1b || (b < 0x20 && b != b'\n' && b != b'\t' && b != b'\r')) {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\x1b' => match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    // CSI: params/intermediates until final byte 0x40..=0x7E
                    for c2 in chars.by_ref() {
                        if ('\x40'..='\x7e').contains(&c2) {
                            break;
                        }
                    }
                }
                Some(']') | Some('P') | Some('_') | Some('^') => {
                    chars.next();
                    // OSC / DCS / APC / PM: until BEL or ST (ESC \)
                    while let Some(c2) = chars.next() {
                        if c2 == '\x07' {
                            break;
                        }
                        if c2 == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                Some(_) => {
                    chars.next();
                }
                None => {}
            },
            '\n' | '\t' | '\r' => out.push(c),
            c if (c as u32) < 0x20 || c == '\x7f' => {}
            c => out.push(c),
        }
    }
    out
}

/// Terminal semantics of `\r`: only the text after the last carriage return
/// is visible. CRLF line endings are treated as plain line endings.
pub fn collapse_cr(line: &str) -> &str {
    let line = line.strip_suffix('\r').unwrap_or(line);
    match line.rfind('\r') {
        Some(i) => {
            let tail = &line[i + 1..];
            if tail.trim().is_empty() {
                // e.g. "progress 100%\r" followed by nothing: keep last frame
                let before = &line[..i];
                match before.rfind('\r') {
                    Some(j) => &before[j + 1..],
                    None => before,
                }
            } else {
                tail
            }
        }
        None => line,
    }
}

fn is_important(line: &str) -> bool {
    let l = line.to_ascii_lowercase();
    const KEYS: [&str; 10] = [
        "error", "fail", "panic", "exception", "traceback", "fatal", "warn", "denied", "abort",
        "assert",
    ];
    KEYS.iter().any(|k| l.contains(k))
}

/// Mask volatile tokens (numbers, hex ids, uuids) to get a line template.
pub fn template(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut token = String::new();
    let emit = |out: &mut String, token: &mut String| {
        if token.is_empty() {
            return;
        }
        let has_digit = token.bytes().any(|b| b.is_ascii_digit());
        let all_hexish = token.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-');
        if has_digit
            && (token
                .bytes()
                .all(|b| b.is_ascii_digit() || b == b'.' || b == b':' || b == b',')
                || (all_hexish && token.len() >= 8))
        {
            out.push_str("<*>");
        } else if token.as_bytes()[0].is_ascii_digit() {
            // Numeric value with unit suffix, e.g. "3.5ms", "128MB", "42s".
            let num_len = token
                .bytes()
                .take_while(|b| b.is_ascii_digit() || *b == b'.' || *b == b',')
                .count();
            let suffix = &token[num_len..];
            if num_len > 0 && !suffix.is_empty() && suffix.len() <= 4 && suffix.bytes().all(|b| b.is_ascii_alphabetic()) {
                out.push_str("<*>");
                out.push_str(suffix);
            } else {
                out.push_str(token);
            }
        } else {
            out.push_str(token);
        }
        token.clear();
    };
    for c in line.chars() {
        if c.is_alphanumeric() || c == '-' || c == '.' || c == ':' || c == ',' {
            token.push(c);
        } else {
            emit(&mut out, &mut token);
            out.push(c);
        }
    }
    emit(&mut out, &mut token);
    out
}

/// L1: squeeze a long output into head + important lines + templates + tail.
/// Returns `None` when the output is not long enough to bother.
pub fn squeeze(
    s: &str,
    long_chars: usize,
    head: usize,
    tail: usize,
    max_important: usize,
    max_templates: usize,
) -> Option<String> {
    if s.len() <= long_chars || s.contains(MARK) {
        return None;
    }
    let lines: Vec<&str> = s.lines().collect();
    if lines.len() <= head + tail + 4 {
        // Few but huge lines (minified JSON, base64...): cut by chars.
        return Some(cut_chars(s, long_chars / 2, long_chars / 4));
    }
    let middle = &lines[head..lines.len() - tail];
    let mut important: Vec<&str> = Vec::new();
    let mut seen_imp: HashMap<String, ()> = HashMap::new();
    let mut groups: Vec<(String, usize)> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    for l in middle {
        let t = template(l);
        if is_important(l) {
            if important.len() < max_important && seen_imp.insert(t.clone(), ()).is_none() {
                important.push(l);
            }
            continue;
        }
        match index.get(&t) {
            Some(&i) => groups[i].1 += 1,
            None => {
                index.insert(t.clone(), groups.len());
                groups.push((t, 1));
            }
        }
    }
    let mut out = String::with_capacity(long_chars);
    for l in &lines[..head] {
        out.push_str(truncate_line(l));
        out.push('\n');
    }
    out.push_str(&format!(
        "{MARK} {} lines condensed ({} chars). Key lines and line templates below]\n",
        middle.len(),
        middle.iter().map(|l| l.len() + 1).sum::<usize>()
    ));
    for l in &important {
        out.push_str(truncate_line(l));
        out.push('\n');
    }
    let mut ranked: Vec<&(String, usize)> = groups.iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1)); // stable: ties keep first-seen order
    let shown = ranked.len().min(max_templates);
    for (t, n) in ranked.iter().take(shown) {
        out.push_str(&format!("[x{n}] {}\n", truncate_line(t)));
    }
    if ranked.len() > shown {
        out.push_str(&format!("{MARK} +{} rarer templates omitted]\n", ranked.len() - shown));
    }
    out.push_str(&format!("{MARK} end of condensed section]\n"));
    for l in &lines[lines.len() - tail..] {
        out.push_str(truncate_line(l));
        out.push('\n');
    }
    if !s.ends_with('\n') {
        out.pop();
    }
    if out.len() >= s.len() { None } else { Some(out) }
}

/// L2: reduce an old output to a few head/tail lines.
pub fn stub_old(s: &str, max_chars: usize, head: usize, tail: usize) -> Option<String> {
    if s.len() <= max_chars || s.contains(MARK) {
        return None;
    }
    let lines: Vec<&str> = s.lines().collect();
    if lines.len() <= head + tail + 2 {
        let cut = cut_chars(s, max_chars / 2, max_chars / 4);
        return if cut.len() >= s.len() { None } else { Some(cut) };
    }
    let mut out = String::new();
    for l in &lines[..head] {
        out.push_str(truncate_line(l));
        out.push('\n');
    }
    let mid = &lines[head..lines.len() - tail];
    out.push_str(&format!(
        "{MARK} {} lines of an older tool output elided to save context]\n",
        mid.len()
    ));
    for l in &lines[lines.len() - tail..] {
        out.push_str(truncate_line(l));
        out.push('\n');
    }
    if !s.ends_with('\n') {
        out.pop();
    }
    if out.len() >= s.len() { None } else { Some(out) }
}

fn truncate_line(l: &str) -> &str {
    const MAX: usize = 400;
    if l.len() <= MAX {
        return l;
    }
    let mut end = MAX;
    while !l.is_char_boundary(end) {
        end -= 1;
    }
    &l[..end]
}

fn cut_chars(s: &str, head: usize, tail: usize) -> String {
    let mut h = head.min(s.len());
    while !s.is_char_boundary(h) {
        h -= 1;
    }
    let mut t = s.len().saturating_sub(tail).max(h);
    while !s.is_char_boundary(t) {
        t += 1;
    }
    format!(
        "{}\n{MARK} {} chars elided]\n{}",
        &s[..h],
        t - h,
        &s[t..]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_ansi_and_osc() {
        let s = "\x1b[31mred\x1b[0m \x1b]8;;http://x\x07link\x1b]8;;\x07 done\x08";
        assert_eq!(strip_ansi(s), "red link done");
    }

    #[test]
    fn collapses_progress_frames() {
        let s = "Downloading 10%\rDownloading 50%\rDownloading 100%\nok\n";
        assert_eq!(lossless(s), "Downloading 100%\nok\n");
    }

    #[test]
    fn crlf_is_kept_as_plain_newline() {
        assert_eq!(lossless("a\r\nb\r\n"), "a\nb\n");
    }

    #[test]
    fn collapses_repeats_and_blanks() {
        let s = "x\nx\nx\nx\n\n\n\ny\ny\n";
        assert_eq!(lossless(s), "x [x4]\n\ny\ny\n");
    }

    #[test]
    fn lossless_is_idempotent() {
        let s = "\x1b[32mok\x1b[0m\r\nline\nline\nline\n\n\n\nend   \n";
        let once = lossless(s);
        assert_eq!(lossless(&once), once);
    }

    #[test]
    fn never_empty() {
        assert!(!lossless("\x1b[2J\x1b[H").is_empty());
    }

    #[test]
    fn template_masks_numbers_and_ids() {
        assert_eq!(
            template("GET /api/user/12345 took 3.5ms id=deadbeef01"),
            "GET /api/user/<*> took <*>ms id=<*>"
        );
    }

    #[test]
    fn squeeze_keeps_errors_head_tail() {
        let mut s = String::from("start\n");
        for i in 0..2000 {
            s.push_str(&format!("compiling crate_{i} v0.{i}.0\n"));
            if i == 1000 {
                s.push_str("error[E0308]: mismatched types\n");
            }
        }
        s.push_str("finished\n");
        let out = squeeze(&s, 6000, 5, 5, 30, 20).unwrap();
        assert!(out.len() < s.len() / 5);
        assert!(out.starts_with("start\n"));
        assert!(out.contains("error[E0308]: mismatched types"));
        assert!(out.trim_end().ends_with("finished"));
        assert!(out.contains("[x"));
        // deterministic
        assert_eq!(out, squeeze(&s, 6000, 5, 5, 30, 20).unwrap());
    }

    #[test]
    fn squeeze_short_is_none() {
        assert!(squeeze("tiny", 6000, 5, 5, 30, 20).is_none());
    }

    #[test]
    fn huge_single_line_is_cut() {
        let s = "a".repeat(50_000);
        let out = squeeze(&s, 6000, 40, 40, 30, 20).unwrap();
        assert!(out.len() < 6000);
        assert!(out.contains("chars elided"));
    }
}
