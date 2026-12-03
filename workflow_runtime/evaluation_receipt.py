"""Project credential values before an evaluator's public text leaves the host."""
import json
import re

from .definition import encode_json
from .evidence import EvidenceRedactor


_DECODER = json.JSONDecoder()
# Search the same boundaries in prose, fenced text, and decoded JSON strings.
# A labelled value takes precedence over any container nested *in* that value.
_BOUNDARY = re.compile(r'''[\[{"]|(?P<key>(?<![\w-])[\w-]+)["']?\s*[:=]\s*''')
_ASSIGNMENT = re.compile(r'\s*[:=]\s*')
_MASK = '[REDACTED]'


def _project(value, redactor: EvidenceRedactor):
    if isinstance(value, dict):
        return {public_receipt(key, redactor): _MASK if redactor.is_credential_key(key) else _project(item, redactor)
                for key, item in value.items()}
    if isinstance(value, list):
        return [_project(item, redactor) for item in value]
    if isinstance(value, str):
        return public_receipt(value, redactor)
    literal = encode_json(value)
    public = redactor.text(literal)
    return value if public == literal else public


def _labelled_value_end(text: str, start: int) -> int:
    try:
        value, end = _DECODER.raw_decode(text, start)
    except json.JSONDecodeError:
        return len(text)  # No trustworthy boundary: do not publish the ambiguous suffix.
    tail = text[end:]
    if not tail or tail.lstrip().startswith((',', ';', '}', ']')) or not tail.strip():
        return end
    if isinstance(value, (dict, list, str)) and tail[0].isspace():
        return end  # The closing bracket or quote delimits this value from following prose.
    return len(text)  # A decoded scalar could just be a prefix of a longer credential.


def _public_prose(text: str, redactor: EvidenceRedactor) -> str:
    # Resolve quoted strings only *after* finding container/field spans. A prose
    # quote just before { could otherwise consume the opening quote of its first key.
    parts = []
    start = cursor = 0
    while (quote := text.find('"', cursor)) != -1:
        if quote > 0 and text[quote - 1] == '\\':
            # Escaping outside a quoted string may be a serialized fragment. If
            # it isn't decodable, there is no safe end for a concealed field.
            parts.append(text[start:quote - 1])
            try:
                fragment = json.loads('"' + text[quote - 1:] + '"')
            except json.JSONDecodeError:
                parts.append(_MASK)
            else:
                parts.append(encode_json(public_receipt(fragment, redactor))[1:-1])
            start = len(text)
            break
        try:
            value, end = _DECODER.raw_decode(text, quote)
        except json.JSONDecodeError:
            cursor = quote + 1
            continue
        projected = public_receipt(value, redactor)
        if value != projected:
            parts.extend((text[start:quote], encode_json(projected)))
            start = end
        cursor = end
    parts.append(text[start:])
    return redactor.text(''.join(parts))


def public_receipt(text: str, redactor: EvidenceRedactor) -> str:
    parts = []
    start = cursor = 0
    while match := _BOUNDARY.search(text, cursor):
        key = match['key']
        if key is None:
            try:
                document, end = _DECODER.raw_decode(text, match.start())
            except json.JSONDecodeError:
                # A fragment may still contain labelled fields; keep scanning inside.
                cursor = match.end()
                continue
            if isinstance(document, str):
                sep = _ASSIGNMENT.match(text, end)
                if sep is None or not redactor.is_credential_key(document):
                    cursor = match.end()
                    continue
                replacement = text[match.start():sep.end()] + encode_json(_MASK)
                end = _labelled_value_end(text, sep.end())
            else:
                replacement = encode_json(_project(document, redactor))
        else:
            if not redactor.is_credential_key(key):
                cursor = match.end()
                continue
            end = _labelled_value_end(text, match.end())
            replacement = match[0] + _MASK
        parts.extend((_public_prose(text[start:match.start()], redactor), replacement))
        start = cursor = end
    parts.append(_public_prose(text[start:], redactor))
    public = ''.join(parts)
    if any(secret and secret in public for secret in redactor.sensitive_values):
        # A host literal can span multiple JSON values or text boundaries.
        return encode_json(_MASK)
    return public
