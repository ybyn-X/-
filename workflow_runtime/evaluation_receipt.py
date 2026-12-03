"""Project credential values before an evaluator's public text leaves the host."""
import json
import re

from .definition import encode_json
from .evidence import EvidenceRedactor


_DECODER = json.JSONDecoder()
# Search the same boundaries in prose, fenced text, and decoded JSON strings.
# A labelled value takes precedence over any container nested *in* that value.
_JSON_ESCAPE = re.compile(r'\\(?:u[dD][89aAbB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}'
                          r'|u[0-9a-fA-F]{4}|["\\/bfnrt])')
_KEY_ASSIGNMENT = re.compile(r'''(?P<key>(?<![\w-])[\w-]+)["']?\s*[:=]\s*''')
_BOUNDARY = re.compile(rf'(?P<escape>{_JSON_ESCAPE.pattern})|[\[{{"]|{_KEY_ASSIGNMENT.pattern}')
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


def _encoded_fragment(text: str, escape: int, redactor: EvidenceRedactor) -> str | None:
    # Include the pending prefix: it may contain the start of a key whose next
    # character is escaped. Do not project any child out of this layer first.
    try:
        decoded = json.loads('"' + text + '"', strict=False)
    except json.JSONDecodeError:
        # Mixed literal/escaped text is not necessarily serialized data. Check a
        # detection-only view with valid escapes resolved; never publish that guess.
        probe = _JSON_ESCAPE.sub(lambda m: json.loads('"' + m[0] + '"'), text)
        if public_receipt(probe, redactor) != probe:
            return redactor.text(text[:escape]) + _MASK
        return None
    public = public_receipt(decoded, redactor)
    if public == decoded:
        return None
    encoded = encode_json(public)[1:-1]
    # Re-encoding a tab, for example, can recreate a literal backslash followed
    # by a credential label. Do not choose the weaker of two competing readings.
    if redactor.text(encoded) != encoded or any(
        redactor.is_credential_key(m['key']) for m in _KEY_ASSIGNMENT.finditer(encoded)
    ):
        return redactor.text(text[:escape]) + _MASK
    return encoded


def public_receipt(text: str, redactor: EvidenceRedactor) -> str:
    # A decoder may discard a private value under a duplicate key. In that
    # case use the projected document, never the original source span.
    def object_from_pairs(pairs):
        nonlocal duplicate_keys
        obj = dict(pairs)
        duplicate_keys |= len(obj) != len(pairs)
        return obj

    duplicate_keys = False
    decoder = json.JSONDecoder(object_pairs_hook=object_from_pairs)
    parts = []
    start = cursor = 0
    literal_start = None
    while match := _BOUNDARY.search(text, cursor):
        if match['escape'] is not None:
            if literal_start != start:
                projected = _encoded_fragment(text[start:], match.start() - start, redactor)
                if projected is not None:
                    parts.append(projected)
                    start = len(text)
                    break
                literal_start = start  # The same pending span needs only one decoding check.
            # The character after a literal backslash can begin a field name.
            cursor = match.start() + 1
            continue
        key = match['key']
        if key is None:
            try:
                duplicate_keys = False
                document, end = decoder.raw_decode(text, match.start())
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
                    public = public_receipt(document, redactor)
                    replacement = text[match.start():end] if public == document else encode_json(public)
                else:
                    cursor = match.end()
                    continue
            else:
                public = _project(document, redactor)
                replacement = text[match.start():end] if not duplicate_keys and public == document else encode_json(public)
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
