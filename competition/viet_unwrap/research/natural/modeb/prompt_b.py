"""Mode-B prompt: expand a skeleton or short draft into a full natural article."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from prompt import REGISTER_NAME, REGISTER_NOTE  # noqa: E402


def build_user_expand(register: str, draft: str) -> str:
    """The expansion instruction plus the outline, identical in training and eval."""
    name = REGISTER_NAME.get(register, register)
    note = REGISTER_NOTE.get(register, '')
    return (
        f'Dưới đây là dàn ý hoặc bản nháp ngắn cho một bài thuộc thể loại {name}. '
        'Hãy viết thành bài hoàn chỉnh như người Việt tự viết, không còn giọng máy.\n'
        'Giữ đủ mọi ý, mọi con số, mọi tên riêng, ngày tháng và trích dẫn trong dàn ý.\n'
        'Được thêm cảm xúc, chi tiết, ví dụ cho tự nhiên, nhưng không bịa thêm số liệu, tên riêng, '
        'ngày tháng hay sự kiện mới.\n'
        + note
        + 'Chỉ in ra bài viết, không thêm lời dẫn hay giải thích.\n\n'
        '<dan-y>\n'
        f'{draft}\n'
        '</dan-y>'
    )


def build_messages_expand(register: str, draft: str, target: str | None = None) -> list[dict]:
    """[user] for inference, [user, assistant] for a training row."""
    messages = [{'role': 'user', 'content': build_user_expand(register, draft)}]
    if target is not None:
        messages.append({'role': 'assistant', 'content': target})
    return messages
