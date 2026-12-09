"""Rewrite-mode prompt: free restructuring of machine-written text, same facts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from prompt import REGISTER_NAME, REGISTER_NOTE  # noqa: E402


def build_user_rewrite(register: str, draft: str) -> str:
    """The rewrite instruction plus the draft, identical in training and eval."""
    name = REGISTER_NAME.get(register, register)
    note = REGISTER_NOTE.get(register, '')
    return (
        f'Đoạn văn dưới đây thuộc thể loại {name} và đọc lên như máy viết. '
        'Hãy viết lại như một người Việt tự viết về đúng nội dung này.\n'
        'Được đổi cấu trúc câu, gộp hoặc tách câu, bỏ lời chào, lời dẫn và những câu sáo rỗng.\n'
        'Giữ nguyên mọi ý, mọi con số, mọi tên riêng, ngày tháng và trích dẫn; không thêm chi tiết mới.\n'
        + note
        + 'Chỉ in ra đoạn văn đã viết lại, không thêm lời dẫn hay giải thích.\n\n'
        '<doan-van>\n'
        f'{draft}\n'
        '</doan-van>'
    )


def build_messages_rewrite(register: str, draft: str, target: str | None = None) -> list[dict]:
    """[user] for inference, [user, assistant] for a training row."""
    messages = [{'role': 'user', 'content': build_user_rewrite(register, draft)}]
    if target is not None:
        messages.append({'role': 'assistant', 'content': target})
    return messages
