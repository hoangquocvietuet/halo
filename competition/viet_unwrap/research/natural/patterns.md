# Mined LLM-vs-human Vietnamese patterns

Trả lời "Có" hoặc "Không" cho từng dòng được đánh số (ví dụ: 1 Có, 2 Không).

- LLM documents: 8584; human documents: 10000 (deduped by human_id); generators: 5; registers: 6; splits: dsel, engine, deval.

`z` is the Fightin' Words log-odds z (positive = LLM marker, negative = human marker); `gens` counts the generators whose own z passes +/-1.96. Each context is at most 12 tokens around the first LLM occurrence, or around a human occurrence when the LLM side never uses it.

## LLM n-grams

| # | ngram | n | z | top registers (z) | gens | context |
|---:|---|---:|---:|---|---:|---|
| 1 | , | 1 | 122.21 | social-comment +49.4, blog +41.4 | 5 | tốc độ xử lý nhanh , thiết kế đẹp mắt và chụp |
| 2 | . | 1 | 106.66 | social-comment +46.2, social-post +31.7 | 5 | , không bị lem nor . ban đầu tôi nghĩ face id |
| 3 | và | 1 | 55.31 | social-comment +26.8, forum +26.0 | 5 | , thiết kế đẹp mắt và chụp hình xóa phông với chất |
| 4 | " | 1 | 55.10 | social-comment +28.4, forum +23.0 | 5 | " máy tính này có tốc độ xử lý nhanh , thiết |
| 5 | : | 1 | 49.75 | social-comment +24.5, bao +22.4 | 5 | bình luận : bài đăng này thật sự phản ánh một tình |
| 6 | sự | 1 | 38.95 | social-comment +18.7, blog +17.8 | 5 | : bài đăng này thật sự phản ánh một tình trạng " |
| 7 | từ | 1 | 37.81 | forum +18.3, social-comment +17.2 | 5 | hoạt động chậm như rùa từ trước đến nay vẫn không được |
| 8 | ." | 1 | 34.67 | social-comment +18.9, forum +18.0 | 5 | lại thấy rất tiện lợi ." nếu bạn muốn thêm thông tin |
| 9 | : " | 2 | 34.51 | social-comment +18.9, blog +14.7 | 5 | thông điệp được cải thiện : " mọi thứ hoạt động bình |
| 10 | thể | 1 | 32.59 | social-comment +20.2, forum +15.2 | 5 | trạng " hiện nay có thể gây tranh cãi , nhưng nó |
| 11 | hơn | 1 | 31.19 | social-comment +16.0, forum +14.1 | 5 | nhà sản xuất sớm giải quyết để trải nghiệm tốt hơn . |
| 12 | ' | 1 | 29.62 | social-comment +15.0, blog +13.0 | 4 | goes around me . i ' m the center . i ' |
| 13 | có thể | 2 | 27.87 | social-comment +17.2, forum +13.6 | 5 | thực trạng " hiện nay có thể gây tranh cãi , nhưng |
| 14 | cảm | 1 | 26.88 | social-comment +13.2, forum +12.6 | 5 | , pin xuống lâu . cảm ơn thế giới điện tử nhiều |
| 15 | hãy | 1 | 26.76 | social-post +14.9, forum +13.9 | 5 | hoặc điều chỉnh nhất định , hãy cho mình biết nhé ! |
| 16 | để | 1 | 26.39 | social-comment +17.5, forum +12.3 | 5 | cung cấp sớm xử lý để khắc phục , nếu không sẽ |
| 17 | ! | 1 | 26.38 | social-post +19.7, social-comment +12.8 | 5 | hoặc điều chỉnh nhất định , hãy cho mình biết nhé ! |
| 18 | tin | 1 | 26.30 | bao +16.8, social-comment +9.8 | 5 | nếu bạn muốn thêm thông tin hoặc điều chỉnh nhất định , |
| 19 | , nhưng | 2 | 25.99 | social-comment +14.5, social-post +11.5 | 5 | id có chút bất tiện , nhưng sau một thời gian sử |
| 20 | cần | 1 | 25.88 | social-comment +14.3, social-post +10.6 | 5 | phải chờ đợi trong lúc cần thiết . hy vọng nhà cung |
| 21 | hoặc | 1 | 25.86 | social-comment +14.3, forum +13.7 | 5 | bạn muốn thêm thông tin hoặc điều chỉnh nhất định , hãy |
| 22 | viết | 1 | 25.02 | social-comment +12.9, blog +9.2 | 5 | cách . về phía người viết bài , cách bày tỏ sự |
| 23 | điều | 1 | 24.96 | social-comment +12.6, forum +12.5 | 5 | muốn thêm thông tin hoặc điều chỉnh nhất định , hãy cho |
| 24 | trọng | 1 | 24.82 | social-post +12.1, forum +11.8 | 5 | chúng ta về tầm quan trọng của sự tôn trọng , chân |
| 25 | một | 1 | 24.21 | social-comment +19.4, social-post +12.3 | 5 | bất tiện , nhưng sau một thời gian sử dụng lại thấy |
| 26 | rõ | 1 | 23.60 | social-comment +10.3, forum +10.0 | 5 | tiến : - giấy phép rõ ràng : thêm " tôi " |
| 27 | câu | 1 | 23.21 | social-comment +10.4, blog +9.9 | 5 | mong muốn . cấu trúc câu tự nhiên , dễ hiểu .) |
| 28 | giữ | 1 | 23.04 | forum +10.4, social-comment +10.2 | 5 | tương tác . nếu muốn giữ ví trí của mình trong cộng |
| 29 | không chỉ | 2 | 22.91 | social-post +13.4, blog +11.4 | 5 | nhọc . tình trạng này không chỉ làm giảm năng suất mà |
| 30 | sẻ | 1 | 22.74 | forum +11.0, social-post +10.2 | 5 | , kết bạn , chia sẻ ) dần bị chuyển hóa thành |
| 31 | bạn | 1 | 22.71 | social-comment +11.4, forum +10.5 | 5 | rất tiện lợi ." nếu bạn muốn thêm thông tin hoặc điều |
| 32 | giúp | 1 | 22.70 | forum +11.1, social-comment +10.9 | 5 | khắc phục không ?"* có ai đó cần giúp không ? 😊 |
| 33 | cách | 1 | 22.64 | social-comment +12.8, forum +11.1 | 5 | tâm đến giá trị nhân cách . về phía người viết bài |
| 34 | chia sẻ | 2 | 22.62 | forum +11.2, social-post +10.1 | 5 | gỡ , kết bạn , chia sẻ ) dần bị chuyển hóa |
| 35 | – | 1 | 22.39 | social-post +16.0, social-comment +8.4 | 4 | năm , vẫn tốt ..." – câu nói này thể hiện sự |
| 36 | ý | 1 | 22.34 | social-comment +12.0, blog +9.5 | 5 | bạc liêu tư cần lưu ý để đảm bảo an toàn . |
| 37 | # | 1 | 22.06 | social-post +18.8, social-comment +7.3 | 5 | ảnh thiếu tính nhân văn . # thựctrạngmạng # tôntrọng # chấmdứtsựvôđịnh |
| 38 | chia | 1 | 21.86 | forum +10.4, social-comment +9.4 | 5 | gỡ , kết bạn , chia sẻ ) dần bị chuyển hóa |
| 39 | ngắn | 1 | 21.70 | bao +12.0, social-comment +8.5 | 5 | tử nhiều !" bình luận ngắn gọn , thân thiện và biểu |
| 40 | : - | 2 | 21.30 | social-post +11.1, forum +8.3 | 4 | samsung này .)"* cải tiến : - giấy phép rõ ràng : |
| 41 | hơn . | 2 | 21.27 | forum +9.9, social-comment +9.8 | 5 | nhà sản xuất sớm giải quyết để trải nghiệm tốt hơn . |
| 42 | mà còn | 2 | 21.08 | social-post +12.9, blog +9.8 | 5 | chỉ làm giảm năng suất mà còn gây nhục nhã khi phải |
| 43 | bản | 1 | 20.58 | bao +14.9, social-comment +6.7 | 5 | . hy vọng sớm có bản cập nhật phần mềm để khắc |
| 44 | thay | 1 | 20.29 | forum +9.8, blog +9.1 | 5 | tương tác chân thành , thay vào đó là sự thử thảm |
| 45 | . - | 2 | 20.25 | social-post +11.7, forum +7.7 | 4 | để thể hiện người nói . - giải thích tự nhiên : |
| 46 | quan | 1 | 20.17 | social-comment +10.3, forum +10.2 | 5 | vật lý mà không hề quan tâm đến giá trị nhân cách |
| 47 | nhiên | 1 | 20.08 | social-comment +12.1, forum +9.3 | 5 | người gặp phải . tuy nhiên , việc dùng từ ngữ " |
| 48 | chỉnh | 1 | 20.07 | blog +9.6, forum +8.0 | 4 | thêm thông tin hoặc điều chỉnh nhất định , hãy cho mình |
| 49 | không | 1 | 20.03 | social-comment +17.8, social-post +11.5 | 5 | với chất lượng cao , không bị lem nor . ban đầu |
| 50 | nếu | 1 | 19.87 | social-comment +13.6, forum +8.9 | 4 | thấy rất tiện lợi ." nếu bạn muốn thêm thông tin hoặc |
| 51 | . hãy | 2 | 19.71 | social-post +11.6, forum +11.5 | 5 | xa so với chất lượng . hãy tìm dòng máy uy tín |
| 52 | hợp | 1 | 19.48 | social-comment +12.0, forum +9.9 | 5 | nghiệm người dùng . phù hợp với nền tảng mạng xã hội |
| 53 | hiểu | 1 | 19.35 | forum +10.0, social-comment +8.5 | 5 | hiển thị " ( dễ hiểu hơn ). - lời kêu gọi |
| 54 | này | 1 | 19.32 | social-comment +12.2, bao +8.5 | 5 | " máy tính này có tốc độ xử lý nhanh , thiết |
| 55 | tránh | 1 | 19.29 | social-comment +9.7, forum +8.9 | 5 | lại cách giao tiếp , tránh biến nơi này thành một " |
| 56 | ràng | 1 | 19.17 | social-post +8.8, social-comment +8.5 | 5 | : - giấy phép rõ ràng : thêm " tôi " để |
| 57 | nhiên , | 2 | 19.01 | social-comment +10.0, forum +9.0 | 5 | người gặp phải . tuy nhiên , việc dùng từ ngữ " |
| 58 | mạnh | 1 | 19.00 | social-comment +9.6, bao +8.0 | 5 | hình ổn , chơi game mạnh miếng không thua máy tính cao |
| 59 | thêm | 1 | 18.92 | social-comment +10.9, blog +8.7 | 5 | lợi ." nếu bạn muốn thêm thông tin hoặc điều chỉnh nhất |
| 60 | rõ ràng | 2 | 18.89 | social-post +8.7, social-comment +8.5 | 5 | tiến : - giấy phép rõ ràng : thêm " tôi " |
| 61 | là một | 2 | 18.79 | social-comment +10.8, social-post +9.7 | 5 | thề , hoặc thậm chí là một nơi " lưu niệm " |
| 62 | những | 1 | 18.61 | social-comment +12.3, blog +10.6 | 5 | nơi " lưu niệm " những kẻ sử dụng hình ảnh cắt |
| 63 | gọn | 1 | 18.57 | bao +8.8, social-post +7.8 | 5 | nhiều !" bình luận ngắn gọn , thân thiện và biểu lộ |
| 64 | kết | 1 | 18.56 | blog +8.4, social-comment +8.4 | 5 | là nơi gặp gỡ , kết bạn , chia sẻ ) dần |
| 65 | việc | 1 | 18.49 | social-comment +13.6, forum +8.6 | 5 | phải . tuy nhiên , việc dùng từ ngữ " ma cấu |
| 66 | thực | 1 | 18.42 | social-comment +11.3, forum +8.5 | 5 | sự thất vọng với " thực trạng " hiện nay có thể |
| 67 | luận | 1 | 18.07 | social-comment +16.9, social-post +3.6 | 5 | bình luận : bài đăng này thật sự phản ánh một tình |
| 68 | khiến | 1 | 18.07 | blog +9.6, social-comment +8.9 | 5 | nề và đứng máy luôn khiến bơm mỏi nhọc . tình trạng |
| 69 | phù hợp | 2 | 18.06 | social-comment +8.7, forum +7.6 | 5 | trải nghiệm người dùng . phù hợp với nền tảng mạng xã |
| 70 | trong | 1 | 17.96 | social-comment +11.4, blog +8.9 | 5 | nhã khi phải chờ đợi trong lúc cần thiết . hy vọng |
| 71 | dễ | 1 | 17.90 | social-comment +8.5, bao +7.1 | 5 | mới hiển thị " ( dễ hiểu hơn ). - lời kêu |
| 72 | phù | 1 | 17.79 | social-comment +8.7, forum +7.5 | 5 | trải nghiệm người dùng . phù hợp với nền tảng mạng xã |
| 73 | thành | 1 | 17.72 | social-comment +10.2, forum +9.2 | 5 | ) dần bị chuyển hóa thành một " chợ trời " của |
| 74 | . tuy nhiên , | 4 | 17.56 | social-comment +8.8, forum +8.4 | 5 | ít người gặp phải . tuy nhiên , việc dùng từ ngữ |
| 75 | động | 1 | 17.50 | social-comment +10.4, forum +7.0 | 4 | máy hoạt động chậm như rùa từ trước đến nay vẫn không |
| 76 | tuy nhiên , | 3 | 17.44 | social-comment +9.1, forum +8.3 | 5 | người gặp phải . tuy nhiên , việc dùng từ ngữ " |
| 77 | --- | 1 | 17.29 | social-post +12.0, blog +7.9 | 5 | được sự hỗ trợ để khắc phục vấn đề này ." --- |
| 78 | tạo | 1 | 17.21 | forum +7.8, social-comment +7.6 | 5 | kèm nhiều ưu đãi còn tạo cơ hội tiết kiệm thêm . |
| 79 | nếu bạn | 2 | 17.20 | social-post +8.4, social-comment +8.4 | 4 | thấy rất tiện lợi ." nếu bạn muốn thêm thông tin hoặc |
| 80 | tự | 1 | 17.16 | social-comment +9.2, forum +8.6 | 5 | nếu bạn muốn diễn đạt tự nhiên hơn , có thể sửa |

## Skeletons

| # | skeleton | n | z | top registers (z) | gens | context |
|---:|---|---:|---:|---|---:|---|
| 81 | _ , _ | 3 | 29.63 | social-comment +18.5, blog +13.8 | 5 | tốc độ xử lý nhanh , thiết kế đẹp mắt và chụp |
| 82 | _ : " | 3 | 29.25 | social-comment +16.0, blog +13.0 | 5 | thông điệp được cải thiện : " mọi thứ hoạt động bình |
| 83 | " _ " | 3 | 27.55 | social-comment +14.1, blog +12.5 | 5 | ánh một tình trạng " kẹt rẫy " trong một số nhóm |
| 84 | _ và _ | 3 | 25.92 | social-comment +14.6, forum +11.5 | 5 | , thiết kế đẹp mắt và chụp hình xóa phông với chất |
| 85 | _ " _ | 3 | 25.54 | social-comment +13.0, blog +10.8 | 5 | phản ánh một tình trạng " kẹt rẫy " trong một số |
| 86 | _ . _ | 3 | 25.43 | social-comment +18.0, forum +11.1 | 4 | cao , không bị lem nor . ban đầu tôi nghĩ face |
| 87 | : " _ | 3 | 22.60 | social-comment +12.4, forum +9.6 | 5 | bình luận : " đt xài ok , pin trâu sạt nhanh |
| 88 | _ # _ | 3 | 22.03 | social-post +19.6, social-comment +7.3 | 5 | ảnh thiếu tính nhân văn . # thựctrạngmạng # tôntrọng # chấmdứtsựvôđịnh |
| 89 | # _ # | 3 | 21.71 | social-post +20.0, social-comment +7.1 | 5 | ảnh thiếu tính nhân văn . # thựctrạngmạng # tôntrọng # chấmdứtsựvôđịnh |
| 90 | # _ # _ | 4 | 21.56 | social-post +19.9, social-comment +7.1 | 5 | ảnh thiếu tính nhân văn . # thựctrạngmạng # tôntrọng # chấmdứtsựvôđịnh |
| 91 | _ # _ # | 4 | 20.39 | social-post +19.1, social-comment +6.3 | 5 | ảnh thiếu tính nhân văn . # thựctrạngmạng # tôntrọng # chấmdứtsựvôđịnh |
| 92 | _ # _ # _ | 5 | 20.22 | social-post +19.0, social-comment +6.2 | 5 | ảnh thiếu tính nhân văn . # thựctrạngmạng # tôntrọng # chấmdứtsựvôđịnh |
| 93 | _ , nhưng | 3 | 20.17 | social-comment +11.1, social-post +8.5 | 5 | id có chút bất tiện , nhưng sau một thời gian sử |
| 94 | # _ # _ # | 5 | 20.10 | social-post +19.1, social-comment +6.3 | 5 | ảnh thiếu tính nhân văn . # thựctrạngmạng # tôntrọng # chấmdứtsựvôđịnh |
| 95 | # _ # _ # _ | 6 | 20.00 | social-post +19.0, social-comment +6.2 | 5 | ảnh thiếu tính nhân văn . # thựctrạngmạng # tôntrọng # chấmdứtsựvôđịnh |
| 96 | _ : " _ | 4 | 19.74 | social-comment +10.9, forum +9.1 | 4 | bình luận : " đt xài ok , pin trâu sạt nhanh |
| 97 | _ " _ " | 4 | 18.23 | social-comment +10.2, blog +8.2 | 5 | ánh một tình trạng " kẹt rẫy " trong một số nhóm |
| 98 | _ nhiên , | 3 | 17.79 | social-comment +9.4, forum +8.4 | 5 | người gặp phải . tuy nhiên , việc dùng từ ngữ " |
| 99 | . _ nhiên , | 4 | 17.73 | social-comment +8.8, forum +8.5 | 5 | ít người gặp phải . tuy nhiên , việc dùng từ ngữ |
| 100 | " _ " _ | 4 | 17.73 | social-comment +9.8, blog +7.5 | 5 | để không phải " chờ đợi " mãi trước máy hỏng . |
| 101 | có thể _ | 3 | 17.03 | social-comment +11.1, forum +7.5 | 5 | " hiện nay có thể gây tranh cãi , nhưng nó cũng |
| 102 | _ . - | 3 | 16.89 | social-post +9.8, forum +6.3 | 4 | nhỏ để dễ theo dõi . - loại bỏ chấp thêm : |
| 103 | . - _ | 3 | 16.64 | social-post +11.1, social-comment +6.0 | 4 | dễ theo dõi . - loại bỏ chấp thêm : bỏ dấu |
| 104 | _ hơn . | 3 | 16.46 | social-comment +7.6, blog +6.7 | 5 | để mở đầu mạnh mẽ hơn . - giảm lặp từ : |
| 105 | _ # _ # _ # | 6 | 16.05 | social-post +15.0, bao +4.8 | 5 | generations ! 🌿🎶 *# hátthen # disảnvănhóa # tuyênquang # unesco * |
| 106 | . _ nhiên | 3 | 16.05 | social-comment +8.8, forum +8.0 | 5 | ít người gặp phải . tuy nhiên , việc dùng từ ngữ |
| 107 | : - _ | 3 | 15.18 | social-post +8.5, forum +6.0 | 4 | này .)"* cải tiến : - giấy phép rõ ràng : thêm |
| 108 | không chỉ là | 3 | 14.51 | social-post +9.8, blog +8.4 | 5 | động của bà hiền không chỉ là sai trái mà còn là |
| 109 | là một _ | 3 | 14.50 | social-post +7.7, social-comment +7.5 | 5 | , hoặc thậm chí là một nơi " lưu niệm " những |
| 110 | , _ và | 3 | 14.39 | social-comment +6.9, social-post +6.1 | 5 | món caramen mềm mịn , thơm ngon và đậm đà hương vị |
| 111 | _ ." _ | 3 | 14.04 | social-comment +7.5, blog +7.2 | 4 | rất mượt , pubg khá mượt ." sửa đổi chi tiết : |
| 112 | và _ . | 3 | 14.02 | blog +7.4, social-comment +7.4 | 5 | cảm thấy mệt mỏi và thất vọng . cần có cách khắc |
| 113 | . điều này | 3 | 13.86 | forum +6.6, social-comment +6.1 | 5 | thật sự thất vọng . điều này không chỉ gây phiền toán |
| 114 | _ ý _ | 3 | 13.58 | forum +6.8, social-comment +5.3 | 5 | thiện hơn ). - gợi ý kiểm tra : thêm ghi chú |
| 115 | , đặc biệt | 3 | 13.57 | social-comment +7.5, social-post +7.3 | 5 | thất vọng sâu sắc , đặc biệt khi mong đợi một trải |
| 116 | _ rõ _ | 3 | 13.14 | social-post +6.6, social-comment +5.3 | 5 | cải tiến : - giấy phép rõ ràng : thêm " tôi |
| 117 | , có thể | 3 | 13.09 | social-comment +7.9, forum +6.5 | 5 | đạt tự nhiên hơn , có thể sửa lại như sau : |
| 118 | . hãy _ | 3 | 13.03 | forum +8.7, blog +6.0 | 5 | nối mạng rất yếu . hãy sửa lại như ban đầu vì |
| 119 | _ . - _ | 4 | 13.00 | social-post +8.5, social-comment +5.0 | 4 | để dễ theo dõi . - loại bỏ chấp thêm : bỏ |
| 120 | bạn có thể | 3 | 12.81 | social-comment +6.0, forum +6.0 | 5 | thể thêm : *" bạn có thể hỗ trợ tôi không ?"* |

## Human n-grams

| # | ngram | n | z | top registers (z) | gens | context |
|---:|---|---:|---:|---|---:|---|
| 121 | thì | 1 | -26.52 | social-post -15.4, forum -13.6 | 5 | thậm chí sau vài tuần thì lag nặng nề và đứng máy |
| 122 | cái | 1 | -14.48 | social-post -6.7, forum -6.6 | 5 | bỏ cụm từ như " cái chơi game " thay thế bằng |
| 123 | “ | 1 | -12.99 | bao -9.9, blog -8.3 | 4 | , nhiều học sinh quen “ cầm tay ” theo lời giáo |
| 124 | mấy | 1 | -10.63 | social-post -5.2, social-comment -4.0 | 5 | . thật tội nghiệp khi mấy kẻ phân biệt chủng tộc lại |
| 125 | ”. | 1 | -10.18 | bao -6.0, blog -5.2 | 4 | trong lành sáng đầu ngày ”. anh gật đầu , gợi ý |
| 126 | ở | 1 | -9.93 | social-post -9.5, bao -4.8 | 5 | lẽ vấn đề không nằm ở pin mà ở cách sử dụng |
| 127 | ... | 1 | -9.83 | social-post -8.4, bao -3.9 | 5 | khi không làm gì được ... nhưng cười thì cười , gượng |
| 128 | chứ | 1 | -9.53 | forum -5.2, social-post -5.0 | 5 | hiệu để nâng giá , chứ không có điểm nổi bật trong |
| 129 | chẳng | 1 | -9.16 | forum -5.8, social-post -4.2 | 5 | hơn nữa : " đây chẳng là đất nga đâu . lập |
| 130 | rồi | 1 | -8.90 | social-post -5.5, forum -5.4 | 4 | đến tháng đã chán ngán rồi ." sửa đổi chi tiết : |
| 131 | lắm | 1 | -8.14 | forum -5.5, ke -2.9 | 4 | hòi , thấy wifi yếu lắm , không được . các bạn |
| 132 | đâu | 1 | -7.78 | forum -4.8, social-post -4.5 | 4 | đây chẳng là đất nga đâu . lập luận của bạn vẫn |
| 133 | lấy | 1 | -7.60 | social-post -3.8, forum -3.7 | 4 | " thay cho " chỉ lấy " để hợp lý hơn . |
| 134 | ” | 1 | -7.37 | bao -6.5, blog -5.6 | 4 | sinh quen “ cầm tay ” theo lời giáo viên , làm |
| 135 | thôi | 1 | -7.28 | forum -5.2, social-post -4.0 | 5 | *" dùng ok thôi , chỉ không thích camera lồi hơi , |
| 136 | ”, | 1 | -7.22 | bao -5.2, forum -3.2 | 4 | đạo đức hồ chí minh ”, đều nhất trí rằng : cách |
| 137 | chả | 1 | -7.10 | forum -4.1, social-post -3.3 | 4 | nhung tâm sự : *' chả mấy nữa mà những đứa nhỏ |
| 138 | vn | 1 | -6.80 | social-post -4.5, blog -2.3 | 5 | giá thị trường sau khi vn - index vượt qua ngưỡng điểm |
| 139 | cứ | 1 | -6.76 | forum -4.4, social-post -4.0 | 4 | tính mà không có căn cứ rõ ràng . hy vọng các |
| 140 | .. | 1 | -6.55 | social-post -4.3, social-comment -3.4 | 4 | gì đến việt cộng cả .. thỉnh lời bạn đừng đoán quá |
| 141 | đấy | 1 | -6.44 | social-post -5.2, forum -2.5 | 4 | hết buồn ở nhà luôn rồi đấy . 😊📸 *( updating ...)* |
| 142 | k | 1 | -6.07 | social-comment -3.8, social-post -3.7 | 4 | khảo nhé . về giá k / lốc hộp , mình thấy |
| 143 | gì | 1 | -5.84 | forum -5.3, social-post -2.5 | 4 | qua kg biết vận đề gì ạh . có thể vấn đề |
| 144 | năm | 1 | -5.69 | social-post -4.2, bao -2.6 | 5 | " đã xài một năm , vẫn tốt ..." – câu nói |
| 145 | . . | 2 | -5.50 | social-post -4.9, blog -0.7 | 4 | - anh cuong do : . . *( lưu ý : câu |
| 146 | này thì | 2 | -5.37 | social-post -2.9, forum -2.4 | 4 | đang cân nhắc mua máy này thì nên suy nghĩ kỹ , |
| 147 | . mà | 2 | -5.16 | forum -2.5, social-post -2.4 | 4 | hoặc không muốn gắn bó . mà có thể vì anh ấy |
| 148 | nhà | 1 | -5.08 | bao -3.0, social-post -2.9 | 4 | cần thiết . hy vọng nhà cung cấp sớm xử lý để |
| 149 | cái gì | 2 | -5.07 | forum -2.6, blog -2.1 | 4 | không biết mình cần mua cái gì , loại nào . chắc |
| 150 | chồng | 1 | -5.05 | forum -4.1, bao -1.4 | 4 | bất lịch sự từ phía chồng . nếu chồng thường xuyên làm |
| 151 | ko có | 2 | -5.03 | social-post -3.7, social-comment -2.3 | 4 | . - diễn đạt " ko có điểm gì nổi bật " |
| 152 | tới | 1 | -5.02 | social-post -3.6, blog -3.1 | 4 | . chúc em thành công trong dự án sắp tới ! 🚗💨 |
| 153 | xong | 1 | -4.99 | forum -3.0, social-post -2.3 | 4 | " mình mới chơi xong to the moon , trò hay . |
| 154 | cho nên | 2 | -4.78 | social-post -2.5, forum -2.4 | 4 | mỗi lần sụp đổ . cho nên , dù khó khăn thế |
| 155 | lắm . | 2 | -4.76 | forum -3.8, ke -2.5 | 4 | , được các cô quý lắm . lần đầu tiên cho con |
| 156 | tí | 1 | -4.76 | social-post -2.2, blog -2.1 | 4 | a liêm ủng hộ thêm tí nữa , rất cảm kích ! |
| 157 | tháng | 1 | -4.66 | social-post -3.9, forum -1.1 | 4 | hành nửa , chưa đến tháng đã chán ngán rồi ." sửa |
| 158 | có cái | 2 | -4.66 | forum -2.5, blog -2.5 | 4 | như sau : " em có cái inova có aux đấy à |
| 159 | giờ | 1 | -4.58 | forum -4.0, social-post -2.2 | 4 | rất ngon , chưa bao giờ bị đơ , pin rất trâu |
| 160 | theo đó , | 3 | -4.50 | social-post -3.3, bao -1.7 | 4 | triển kinh tế . theo đó , các kế hoạch thoái vốn |

## Document features

| # | feature | LLM median | human median | Cliff's d | registers (largest d) | gens |
|---:|---|---:|---:|---:|---|---:|
| 161 | para_count | 2.00 | 1.00 | +0.46 | bao +0.58; ke +0.58 | 5 |
| 162 | colons_per_sent | 0.00 | 0.00 | +0.29 | bao +0.37; social-comment +0.36 | 5 |
| 163 | sent_len_sd | 6.97 | 4.00 | +0.25 | social-comment +0.73; bao +0.30 | 5 |
| 164 | sent_len_mean | 20.25 | 23.50 | -0.20 | bao -0.30; social-post -0.28 | 5 |
| 165 | exclaim_per_sent | 0.00 | 0.00 | +0.14 | social-post +0.32; social-comment +0.21 | 5 |
| 166 | dashes_per_sent | 0.00 | 0.00 | +0.12 | social-post +0.21; blog +0.16 | 4 |
| 167 | pron_ban_per_100 | 0.00 | 0.00 | +0.12 | social-post +0.16; social-comment +0.14 | 5 |
| 168 | emoji_per_100 | 0.00 | 0.00 | +0.10 | social-post +0.26; social-comment +0.10 | 5 |
| 169 | bullet_line_rate | 0.00 | 0.00 | +0.08 | social-post +0.20; social-comment +0.07 | 4 |
| 170 | closes_cta | 0.00 | 0.00 | +0.07 | social-post +0.14; blog +0.08 | 5 |
| 171 | sents_per_para | 2.00 | 2.00 | +0.06 | social-comment +0.53; social-post -0.23 | 3 |
| 172 | qmark_per_sent | 0.00 | 0.00 | +0.06 | social-comment +0.11; social-post +0.07 | 3 |
| 173 | abbrev_per_100 | 0.00 | 0.00 | -0.06 | social-comment -0.16; social-post -0.16 | 5 |
| 174 | pron_chung_ta_per_100 | 0.00 | 0.00 | +0.04 | social-post +0.10; social-comment +0.05 | 5 |
| 175 | commas_per_sent | 1.00 | 1.00 | +0.04 | social-comment +0.32; bao -0.17 | 3 |
| 176 | pron_ta_per_100 | 0.00 | 0.00 | +0.03 | social-post +0.08; social-comment +0.06 | 5 |
| 177 | pron_moi_nguoi_per_100 | 0.00 | 0.00 | +0.03 | social-comment +0.04; ke +0.04 | 5 |
| 178 | pron_em_per_100 | 0.00 | 0.00 | -0.02 | social-post -0.05; forum -0.04 | 5 |
| 179 | opens_address | 0.00 | 0.00 | +0.02 | forum +0.06; social-post +0.02 | 2 |
| 180 | pron_anh_per_100 | 0.00 | 0.00 | -0.01 | ke +0.09; social-post -0.04 | 4 |
| 181 | particle_per_100 | 0.00 | 0.00 | -0.01 | forum -0.05; social-post -0.01 | 4 |
| 182 | pron_cac_ban_per_100 | 0.00 | 0.00 | +0.01 | forum +0.02; social-post +0.02 | 5 |
| 183 | pron_minh_per_100 | 0.00 | 0.00 | -0.01 | forum -0.21; social-comment +0.06 | 3 |
| 184 | pron_chi_per_100 | 0.00 | 0.00 | -0.01 | social-post -0.02; forum -0.01 | 5 |
| 185 | pron_toi_per_100 | 0.00 | 0.00 | -0.01 | blog -0.06; social-comment +0.06 | 3 |
| 186 | semicolons_per_sent | 0.00 | 0.00 | -0.01 | social-post -0.06; ke -0.03 | 4 |
| 187 | latin_per_100 | 14.10 | 14.71 | +0.01 | ke +0.18; social-post -0.13 | 1 |
| 188 | summary_opener | 0.00 | 0.00 | -0.01 | social-comment -0.02; bao -0.00 | 5 |
| 189 | repeat_letter_per_100 | 0.00 | 0.00 | -0.00 | social-post -0.01; forum -0.00 | 4 |
| 190 | pron_to_per_100 | 0.00 | 0.00 | -0.00 | forum -0.01; blog -0.00 | 4 |
| 191 | pron_tui_per_100 | 0.00 | 0.00 | -0.00 | social-post -0.01; social-comment -0.00 | 4 |

