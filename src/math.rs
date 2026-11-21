use crate::Result;

pub fn evaluate(s: &str) -> Result<i64> {
    if s.len() > 512 {
        return Err("Expressions may contain up to 512 bytes.".into());
    }
    let mut parser = Parser {
        s: s.as_bytes(),
        i: 0,
    };
    let value = parser.expr(0, 0)?;
    if parser.next().is_some() {
        return Err("Unexpected text after the expression.".into());
    }
    Ok(value)
}
struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}
impl Parser<'_> {
    fn next(&mut self) -> Option<u8> {
        while self.s.get(self.i).is_some_and(u8::is_ascii_whitespace) {
            self.i += 1;
        }
        self.s.get(self.i).copied()
    }
    fn expr(&mut self, minimum: u8, depth: u8) -> Result<i64> {
        if depth > 32 {
            return Err("Expression nesting exceeds 32.".into());
        }
        let mut lhs = match self.next() {
            Some(b'(') => {
                self.i += 1;
                let x = self.expr(0, depth + 1)?;
                if self.next() != Some(b')') {
                    return Err("Missing closing parenthesis.".into());
                }
                self.i += 1;
                x
            }
            Some(b'-') => {
                self.i += 1;
                self.expr(3, depth + 1)?
                    .checked_neg()
                    .ok_or("Integer overflow.")?
            }
            Some(b'0'..=b'9') => {
                let start = self.i;
                while self.s.get(self.i).is_some_and(u8::is_ascii_digit) {
                    self.i += 1;
                }
                std::str::from_utf8(&self.s[start..self.i])
                    .unwrap()
                    .parse()
                    .map_err(|_| "Integer overflow.")?
            }
            _ => return Err("Expected an integer or parenthesized expression.".into()),
        };
        while let Some(op) = self.next() {
            let prec = match op {
                b'+' | b'-' => 1,
                b'*' | b'/' | b'%' => 2,
                _ => break,
            };
            if prec < minimum {
                break;
            }
            self.i += 1;
            let rhs = self.expr(prec + 1, depth + 1)?;
            lhs = match op {
                b'+' => lhs.checked_add(rhs),
                b'-' => lhs.checked_sub(rhs),
                b'*' => lhs.checked_mul(rhs),
                b'/' => lhs.checked_div(rhs),
                _ => lhs.checked_rem(rhs),
            }
            .ok_or("Integer overflow or division by zero.")?;
        }
        Ok(lhs)
    }
}
