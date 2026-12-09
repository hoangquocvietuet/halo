"""The one unwrap prompt: training rows and the eval build call the same functions."""

REGISTER_NAME = {
    'ke': 'văn kể',
    'bao': 'tin báo',
    'blog': 'blog chia sẻ',
    'forum': 'diễn đàn',
    'giai-thich': 'giải thích',
    'social-post': 'bài đăng mạng xã hội',
    'social-comment': 'bình luận mạng xã hội',
}

# Registers whose voice needs more than the shared wording; every other register adds nothing.
REGISTER_NOTE = {
    'social-post': ('Đây là bài của một người thật đăng lên mạng xã hội: giọng đời thường, chỗ nào thân mật '
                    'thì thân mật, giữ nguyên cách xuống dòng giữa các đoạn và giữ nguyên quan điểm của '
                    'người viết.\n'),
    'social-comment': ('Đây là bình luận ngắn của một người thật: có thể giữ từ lóng, tiếng lóng mạng và cách '
                       'viết tắt quen thuộc, nhưng giữ nguyên quan điểm của người viết.\n'),
}


def build_user(register: str, draft: str) -> str:
    """The instruction plus the draft, identical in training and eval."""
    name = REGISTER_NAME.get(register, register)
    note = REGISTER_NOTE.get(register, '')
    return (
        f'Đoạn văn dưới đây thuộc thể loại {name}. Hãy viết lại sao cho đọc lên như người Việt tự viết, '
        'không còn giọng máy.\n'
        'Giữ nguyên mọi ý, mọi con số và mọi tên riêng.\n'
        + note
        + 'Chỉ sửa những chỗ nghe máy móc, chỗ nào đã tự nhiên thì để nguyên.\n'
        'Nếu cả đoạn đã tự nhiên thì giữ y nguyên, không sửa gì.\n'
        'Chỉ in ra đoạn văn đã viết lại, không thêm lời dẫn hay giải thích.\n\n'
        '<doan-van>\n'
        f'{draft}\n'
        '</doan-van>'
    )


def build_messages(register: str, draft: str, target: str | None = None) -> list[dict]:
    """[user] for inference, [user, assistant] for a training row."""
    messages = [{'role': 'user', 'content': build_user(register, draft)}]
    if target is not None:
        messages.append({'role': 'assistant', 'content': target})
    return messages
