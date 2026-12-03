"""Project credential values before an evaluator's public text leaves the host."""
import json
import re

from .definition import encode_json
from .evidence import EvidenceRedactor


_DECODER = json.JSONDecoder()
# Search the same boundaries in prose, fenced text, and decoded JSON strings.
# A labelled value takes precedence over any container nested *in* that value.
_BOUNDARY = re.compile(r'''(?P<escape>\\(?:["\\]|u[0-9a-fA-F]{4}))|[\[{"]|'''
                       r'''(?P<key>(?<![\w-])[\w-]+)["']?\s*[:=]\s*''')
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


def _encloses_document(text: str) -> bool:
    # Quoted prose can consume the opening quote of a raw key. Only commit to
    # this interpretation if unwrapping whole layers leads to a JSON container.
    while isinstance(text, str):
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            try:
                decoded = json.loads('"' + text + '"', strict=False)
            except json.JSONDecodeError:
                return False
            if decoded == text:
                return False
        text = decoded
    return isinstance(text, (dict, list))


def _encoded_fragment(text: str, escape: int, redactor: EvidenceRedactor) -> str:
    # Include the pending prefix: it may contain the start of a key whose next
    # character is escaped. Do not project any child out of this layer first.
    try:
        decoded = json.loads('"' + text + '"', strict=False)
    except json.JSONDecodeError:
        return redactor.text(text[:escape]) + _MASK
    public = public_receipt(decoded, redactor)
    return text if public == decoded else encode_json(public)[1:-1]


def public_receipt(text: str, redactor: EvidenceRedactor) -> str:
    parts = []
    start = cursor = 0
    while match := _BOUNDARY.search(text, cursor):
        if match['escape'] is not None:
            parts.append(_encoded_fragment(text[start:], match.start() - start, redactor))
            start = len(text)
            break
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
                if sep is not None and redactor.is_credential_key(document):
                    replacement = text[match.start():sep.end()] + encode_json(_MASK)
                    end = _labelled_value_end(text, sep.end())
                elif ((not text[:match.start()].strip() and not text[end:].strip())
                      or ('\\' in text[match.start():end] and _encloses_document(document))):
                    replacement = encode_json(public_receipt(document, redactor))
                else:
                    cursor = match.end()
                    continue
            else:
                replacement = encode_json(_project(document, redactor))
        else:
            if not redactor.is_credential_key(key):
                cursor = match.end()
                continue
            end = _labelled_value_end(text, match.end())
            replacement = match[0] + _MASK
        parts.extend((redactor.text(text[start:match.start()]), replacement))
        start = cursor = end
    parts.append(redactor.text(text[start:]))
    public = ''.join(parts)
    if any(secret and secret in public for secret in redactor.sensitive_values):
        # A host literal can span multiple JSON values or text boundaries.
        return encode_json(_MASK)
    return public
