# Mined LLM-vs-human Vietnamese patterns

Trả lời "Có" hoặc "Không" cho từng dòng được đánh số (ví dụ: 1 Có, 2 Không).

- LLM documents: 6056; human documents: 6056 (deduped by human_id); generators: 5; registers: 6; splits: dsel, engine, deval.

`z` is the Fightin' Words log-odds z (positive = LLM marker, negative = human marker); `gens` counts the generators whose own document-frequency z passes +/-1.96. Rates are occurrences per 1000 syllables. Each context is at most 12 tokens around the first LLM occurrence, or a human occurrence when the LLM side never uses it.

## LLM n-grams

| # | ngram | n | z | rate/1k LLM | rate/1k human | top registers (z) | gens | context |
|---:|---|---:|---:|---:|---:|---|---:|---|
| 1 | sự | 1 | 25.87 | 6.18 | 2.73 | social-post +15.6, forum +14.6 | 5 | vấn đề này thực sự rất khó . lại cứ hỏi ' |
| 2 | và | 1 | 21.54 | 16.62 | 11.43 | forum +14.8, bao +11.5 | 5 | trở nên nhẹ nhàng hơn và xác định đó không phải là |
| 3 | hãy | 1 | 21.09 | 2.07 | 0.48 | social-post +14.7, forum +11.4 | 5 | bận rộn , cha mẹ hãy nhớ gia đình luôn là điều |
| 4 | tin | 1 | 18.01 | 3.49 | 1.66 | bao +13.5, social-post +11.3 | 5 | kỷ luật ." ( bản tin ngắn gọn , rõ ràng và |
| 5 | không chỉ | 2 | 17.04 | 1.12 | 0.14 | social-post +13.1, blog +7.6 | 5 | viên tốt nghiệp ngành này không chỉ cần bằng cấp mà còn |
| 6 | trọng | 1 | 16.70 | 2.33 | 0.97 | social-post +11.7, forum +10.0 | 5 | đình luôn là điều quan trọng nhất . hãy dành thời gian |
| 7 | , nhưng | 2 | 16.06 | 2.25 | 0.95 | social-post +12.2, blog +5.8 | 5 | chưa từng có điều này , nhưng lần này chúng ta đã |
| 8 | cảm | 1 | 15.80 | 2.98 | 1.49 | forum +9.9, social-post +8.4 | 5 | trai bà mắc bệnh trầm cảm , khiến gia đình thêm lo |
| 9 | cần | 1 | 15.67 | 2.68 | 1.28 | social-post +10.8, forum +6.7 | 5 | biết : " chúng tôi cần kiểm tra lại cụ thể và |
| 10 | mà còn | 2 | 15.55 | 0.93 | 0.09 | social-post +11.9, blog +6.8 | 5 | không chỉ cần bằng cấp mà còn phải có kỹ năng thực |
| 11 | thể | 1 | 15.51 | 5.29 | 3.25 | forum +11.6, social-post +9.5 | 5 | vụ sẽ theo dõi cụ thể quyết định kỷ luật ." ( |
| 12 | rõ | 1 | 15.48 | 1.45 | 0.47 | social-post +10.1, forum +7.6 | 5 | ( bản tin ngắn gọn , rõ ràng và trong từ ) |
| 13 | . hãy | 2 | 15.40 | 0.94 | 0.07 | social-post +11.0, forum +7.7 | 5 | là điều quan trọng nhất . hãy dành thời gian để yêu |
| 14 | sẻ | 1 | 14.67 | 1.45 | 0.52 | social-post +10.9, forum +7.5 | 5 | già xuân ', anh chia sẻ về những dự định sáng tác |
| 15 | chia sẻ | 2 | 14.61 | 1.39 | 0.48 | social-post +10.8, forum +7.6 | 5 | ' già xuân ', anh chia sẻ về những dự định sáng |
| 16 | có thể | 2 | 14.49 | 3.06 | 1.65 | forum +10.2, social-post +9.1 | 5 | gian dài , chúng ta có thể châm chước một cách hợp |
| 17 | ngắn | 1 | 14.00 | 0.85 | 0.17 | bao +8.6, social-post +7.0 | 5 | luật ." ( bản tin ngắn gọn , rõ ràng và trong |
| 18 | giữ | 1 | 13.78 | 1.47 | 0.58 | social-post +8.6, forum +7.6 | 5 | " cỏ ". *( giúp giữ nguyên ý nghĩa nhưng dễ đọc |
| 19 | hoặc | 1 | 13.45 | 1.98 | 0.95 | forum +11.2, social-post +6.6 | 5 | câu hỏi ngắn yêu cầu trả lời ngắn gọn hoặc chỉ . |
| 20 | hơn | 1 | 13.43 | 4.24 | 2.64 | forum +8.7, blog +7.9 | 5 | để trở nên nhẹ nhàng hơn và xác định đó không phải |
| 21 | giúp | 1 | 13.36 | 1.73 | 0.78 | forum +8.4, blog +6.8 | 5 | chính quyền gần dân giúp nắm bắt , quản lý và phát |
| 22 | chia | 1 | 12.95 | 1.63 | 0.73 | social-post +10.0, forum +6.3 | 5 | ' già xuân ', anh chia sẻ về những dự định sáng |
| 23 | ràng | 1 | 12.43 | 0.67 | 0.13 | social-post +8.9, forum +4.9 | 5 | ( bản tin ngắn gọn , rõ ràng và trong từ ) |
| 24 | gọn | 1 | 12.36 | 0.60 | 0.05 | social-post +7.0, bao +5.6 | 5 | ." ( bản tin ngắn gọn , rõ ràng và trong từ |
| 25 | rõ ràng | 2 | 12.29 | 0.63 | 0.12 | social-post +8.8, forum +4.9 | 5 | ( bản tin ngắn gọn , rõ ràng và trong từ ) |
| 26 | chỉnh | 1 | 12.23 | 0.79 | 0.22 | social-post +7.4, blog +6.0 | 4 | thấy phần này chưa hoàn chỉnh . theo quan điểm của mình |
| 27 | , hãy | 2 | 11.99 | 0.55 | 0.07 | social-post +8.2, forum +6.3 | 5 | nếu không thể thực hiện , hãy nhớ rằng cuộc đời còn |
| 28 | quan trọng | 2 | 11.98 | 0.97 | 0.35 | social-post +9.5, forum +6.0 | 5 | gia đình luôn là điều quan trọng nhất . hãy dành thời |
| 29 | câu | 1 | 11.96 | 1.48 | 0.69 | social-post +7.7, blog +5.3 | 5 | đề xuất : bỏ phần câu , thay bằng câu hỏi ngắn |
| 30 | thông tin | 2 | 11.89 | 1.38 | 0.62 | social-post +9.7, bao +5.2 | 5 | lại cụ thể và gửi thông tin tới báo chí sau ." |
| 31 | hơn . | 2 | 11.83 | 1.01 | 0.38 | forum +7.9, social-post +7.0 | 5 | khiến trẻ em vui tươi hơn . tình cảnh đã được cải |
| 32 | tránh | 1 | 11.65 | 0.86 | 0.29 | social-post +8.2, forum +6.2 | 4 | zoom rất quan trọng để tránh rò rỉ dữ liệu và xâm |
| 33 | vững | 1 | 11.62 | 0.61 | 0.14 | social-post +7.1, blog +5.2 | 5 | xu hướng phát triển bền vững . sinh viên tốt nghiệp ngành |
| 34 | là một | 2 | 11.60 | 1.52 | 0.73 | social-post +10.8, forum +4.9 | 5 | đồng nghiệp thuộc công ty là một biệt thự xinh đẹp , |
| 35 | phù hợp | 2 | 11.53 | 0.65 | 0.16 | social-post +6.8, forum +6.2 | 4 | về sự đồng thuận và phù hợp trong công tác nhân sự |
| 36 | chỉ là | 2 | 11.43 | 0.82 | 0.28 | social-post +10.5, blog +5.2 | 4 | khi làm . mọi thứ chỉ là nghĩa vụ , không có |
| 37 | điều | 1 | 11.09 | 3.32 | 2.15 | forum +7.4, blog +6.6 | 5 | nhớ gia đình luôn là điều quan trọng nhất . hãy dành |
| 38 | ý nghĩa | 2 | 11.07 | 0.57 | 0.13 | social-post +6.1, forum +6.1 | 4 | ". *( giúp giữ nguyên ý nghĩa nhưng dễ đọc hơn , |
| 39 | và sự | 2 | 11.03 | 0.47 | 0.05 | social-post +6.6, forum +5.7 | 4 | . cần thêm thông tin và sự hỗ trợ để tiến hành |
| 40 | nhé ! | 2 | 11.00 | 0.47 | 0.07 | social-post +8.8, forum +4.5 | 5 | v . v .), mình có thể hỗ trợ thêm nhé ! |
| 41 | nếu bạn | 2 | 10.92 | 0.51 | 0.10 | social-post +8.1, blog +4.2 | 4 | nhất cho người stress ⚠️ nếu bạn thường xuyên uống nước tăng |
| 42 | thay | 1 | 10.89 | 1.28 | 0.61 | forum +6.9, social-post +6.0 | 4 | khi vừa ra tù . thay vào đó , anh đợi đến |
| 43 | hiểu | 1 | 10.87 | 1.46 | 0.74 | forum +7.4, social-post +5.7 | 4 | còn nhiều người dân thiếu hiểu biết về pháp luật nói chung |
| 44 | phù | 1 | 10.83 | 0.66 | 0.20 | forum +6.1, social-post +6.0 | 4 | về sự đồng thuận và phù hợp trong công tác nhân sự |
| 45 | an toàn | 2 | 10.80 | 0.69 | 0.22 | social-post +8.2, forum +4.2 | 5 | voip ” do chi hội an toàn thông tin ( vnisa ) |
| 46 | cảm xúc | 2 | 10.78 | 0.50 | 0.10 | forum +7.2, blog +5.2 | 4 | nhiều kỷ niệm và trải qua nhiều cung bậc cảm xúc . |
| 47 | hiệu quả | 2 | 10.69 | 0.67 | 0.21 | social-post +7.2, bao +5.4 | 5 | và phát triển địa bàn hiệu quả , thuận lợi trong công |
| 48 | quan | 1 | 10.66 | 3.17 | 2.07 | forum +8.0, social-post +8.0 | 5 | gia đình luôn là điều quan trọng nhất . hãy dành thời |
| 49 | đầy | 1 | 10.65 | 0.86 | 0.34 | social-post +7.3, blog +6.2 | 5 | cup u hứa hẹn là đầy khó khăn trên đường đến chức |
| 50 | facebook | 1 | 10.64 | 0.44 | 0.04 | social-post +3.6, blog +2.5 | 4 | cho hay hiện các trang facebook và cổng thông tin với nhiệm |
| 51 | . điều | 2 | 10.53 | 0.50 | 0.11 | social-post +5.7, forum +5.5 | 4 | tìm mua , nhắc đến . điều này cho thấy sức sống |
| 52 | hỗ | 1 | 10.51 | 0.82 | 0.31 | social-post +6.3, forum +6.1 | 5 | đang chờ được hưởng chính sách hỗ trợ từ địa phương . |
| 53 | hỗ trợ | 2 | 10.50 | 0.82 | 0.31 | social-post +6.2, forum +6.1 | 5 | đang chờ được hưởng chính sách hỗ trợ từ địa phương . |
| 54 | thể hiện | 2 | 10.39 | 0.58 | 0.17 | forum +6.0, social-post +5.6 | 4 | vào sáng tháng , hùng thể hiện những hành vi bất thường |
| 55 | còn là | 2 | 10.39 | 0.43 | 0.07 | social-post +8.3, blog +4.9 | 4 | tươi , cây cảnh mà còn là không gian sống động , |
| 56 | cộng đồng | 2 | 10.37 | 0.65 | 0.21 | social-post +8.3, bao +4.2 | 5 | thơ , trẻ em và cộng đồng giao lưu , khai thác |
| 57 | đảm bảo | 2 | 10.37 | 0.66 | 0.22 | bao +6.7, social-post +5.2 | 4 | lúa bị hư hại để đảm bảo người dân được đền bù |
| 58 | tạo | 1 | 10.35 | 1.32 | 0.66 | social-post +6.4, forum +6.0 | 5 | trình nghiên cứu lớn nhằm tạo kỳ thi công khai , minh |
| 59 | khiến | 1 | 10.34 | 1.21 | 0.59 | blog +7.2, social-post +6.2 | 5 | mắc bệnh trầm cảm , khiến gia đình thêm lo lắng và |
| 60 | lắng | 1 | 10.32 | 0.59 | 0.18 | forum +6.7, social-post +5.6 | 5 | cảm , khiến gia đình thêm lo lắng và bất an . |
| 61 | . tuy nhiên , | 4 | 10.30 | 0.59 | 0.17 | social-post +5.5, forum +5.0 | 4 | chiến thắng lịch sử . tuy nhiên , đến nay , đội |
| 62 | bạn có | 2 | 10.25 | 0.58 | 0.17 | social-post +6.7, forum +5.5 | 5 | kiệu và khu ... ( bạn có muốn thêm thông tin chi |
| 63 | sức khỏe | 2 | 10.20 | 0.61 | 0.19 | social-post +8.8, forum +3.9 | 5 | thể kể thêm tình trạng sức khỏe trước đó hoặc phương pháp |
| 64 | nhiên , | 2 | 10.18 | 0.84 | 0.34 | forum +6.5, social-post +5.3 | 4 | tuy nhiên , tiền vệ người brazil đã chính thức ra mắt |
| 65 | khỏe | 1 | 10.15 | 0.81 | 0.32 | social-post +9.0, forum +3.8 | 5 | kể thêm tình trạng sức khỏe trước đó hoặc phương pháp điều |
| 66 | . điều này | 3 | 10.12 | 0.41 | 0.06 | social-post +6.1, bao +4.6 | 4 | mua , nhắc đến . điều này cho thấy sức sống lâu |
| 67 | hành động | 2 | 10.09 | 0.59 | 0.18 | social-post +7.1, bao +4.5 | 4 | để bắt đầu lại . hành động quyết tâm mới là key |
| 68 | cùng nhau | 2 | 10.03 | 0.39 | 0.05 | social-post +8.1, blog +3.2 | 5 | tròn năm ngày cưới , cùng nhau vui mừng đón ngày đặc |
| 69 | cuộc sống | 2 | 10.03 | 0.89 | 0.38 | blog +7.0, social-post +6.5 | 4 | hy vọng con sẽ có cuộc sống tốt đẹp ."* ( từ |
| 70 | . mỗi | 2 | 10.00 | 0.41 | 0.07 | blog +5.7, social-post +5.4 | 4 | con thường không ngủ yên . mỗi đêm con đều quấy , |
| 71 | không chỉ là | 3 | 9.91 | 0.45 | 0.02 | social-post +6.9, blog +4.7 | 5 | phong . nơi đây không chỉ là điểm mua sắm hoa tươi |
| 72 | ý | 1 | 9.91 | 2.28 | 1.42 | social-post +6.8, forum +5.0 | 5 | ý kiến đề xuất : bỏ phần câu , thay bằng câu |
| 73 | bản | 1 | 9.83 | 2.00 | 1.21 | bao +11.3, ke +3.2 | 5 | định kỷ luật ." ( bản tin ngắn gọn , rõ ràng |
| 74 | cách | 1 | 9.82 | 2.85 | 1.87 | forum +8.4, blog +5.0 | 5 | để theo đuổi đam mê nghề nghiệp một cách trọn vẹn . |
| 75 | , khiến | 2 | 9.80 | 0.39 | 0.07 | social-post +6.6, blog +3.8 | 5 | bà mắc bệnh trầm cảm , khiến gia đình thêm lo lắng |
| 76 | hy vọng | 2 | 9.79 | 0.48 | 0.13 | social-post +6.1, blog +4.6 | 5 | đã sinh nó ra . hy vọng con sẽ có cuộc sống |
| 77 | điều này | 2 | 9.64 | 0.60 | 0.21 | social-post +5.9, forum +5.2 | 4 | việt nam chưa từng có điều này , nhưng lần này chúng |
| 78 | bạn | 1 | 9.57 | 4.21 | 3.01 | social-post +9.2, ke +3.9 | 5 | ông ân ( tuổi ), bạn của tác giả trên hanoinet , |
| 79 | tuy nhiên , | 3 | 9.54 | 0.68 | 0.26 | forum +5.8, social-post +4.9 | 4 | tuy nhiên , tiền vệ người brazil đã chính thức ra mắt |
| 80 | trở nên | 2 | 9.52 | 0.45 | 0.12 | social-post +5.8, blog +4.4 | 5 | tiến kỳ thi này để trở nên nhẹ nhàng hơn và xác |

## Skeletons

| # | skeleton | n | z | rate/1k LLM | rate/1k human | top registers (z) | gens | context |
|---:|---|---:|---:|---:|---:|---|---:|---|
| 81 | _ # _ | 3 | 25.06 | 3.12 | 0.10 | social-post +23.7, forum +3.9 | 5 | rạng ngời hơn ngày hôm nay . # khôngn evergiveup # tiếnlên |
| 82 | # _ # | 3 | 23.61 | 3.09 | 0.07 | social-post +22.5, forum +3.9 | 5 | rạng ngời hơn ngày hôm nay . # khôngn evergiveup # tiếnlên |
| 83 | # _ # _ | 4 | 23.16 | 3.06 | 0.07 | social-post +22.1, forum +3.9 | 5 | rạng ngời hơn ngày hôm nay . # khôngn evergiveup # tiếnlên |
| 84 | _ # _ # | 4 | 18.55 | 2.13 | 0.04 | social-post +17.8, forum +3.2 | 5 | này ! 🙌 # kếtoán # quyếttoán # đốitáctíncậy # minhbạchtàichính --- |
| 85 | _ # _ # _ | 5 | 18.10 | 2.10 | 0.04 | social-post +17.4, forum +3.2 | 5 | ! 🙌 # kếtoán # quyếttoán # đốitáctíncậy # minhbạchtàichính --- * |
| 86 | # _ # _ # | 5 | 17.17 | 2.10 | 0.03 | social-post +16.5, forum +3.2 | 5 | này ! 🙌 # kếtoán # quyếttoán # đốitáctíncậy # minhbạchtàichính --- |
| 87 | # _ # _ # _ | 6 | 17.13 | 2.08 | 0.03 | social-post +16.5, forum +3.2 | 5 | này ! 🙌 # kếtoán # quyếttoán # đốitáctíncậy # minhbạchtàichính --- |
| 88 | . - _ | 3 | 15.14 | 0.91 | 0.14 | social-post +14.1, bao +2.6 | 4 | mạnh độ tuổi trẻ . - ghi rõ năm sinh ( ) |
| 89 | " _ " | 3 | 14.79 | 1.15 | 0.31 | social-post +11.9, blog +5.7 | 5 | càng có cớ giận " giáo sư " wenger khi biết welbeck |
| 90 | _ : " | 3 | 14.12 | 0.78 | 0.07 | social-post +11.4, forum +4.3 | 5 | bản tin ngắn : " sau nhiều ngày không được tắm rửa |
| 91 | _ . - | 3 | 13.96 | 0.89 | 0.20 | social-post +12.6, bao +2.8 | 4 | con trai chị em gái . - con gái anh được giao |
| 92 | _ " _ | 3 | 13.69 | 1.10 | 0.34 | social-post +12.4, blog +4.1 | 5 | họ càng có cớ giận " giáo sư " wenger khi biết |
| 93 | _ , nhưng | 3 | 12.54 | 1.13 | 0.42 | social-post +8.8, blog +5.1 | 4 | : *" thu là đúng , nhưng quan trọng là thu như |
| 94 | _ # _ # _ # | 6 | 11.79 | 1.23 | 0.01 | social-post +11.7, forum +2.3 | 5 | ! 🙌 # kếtoán # quyếttoán # đốitáctíncậy # minhbạchtàichính --- * |
| 95 | : - _ | 3 | 10.76 | 0.51 | 0.10 | social-post +9.5, forum +1.6 | 4 | khoa huyện mường la : - lãnh đạo : bác sỹ tòng |
| 96 | _ và _ | 3 | 10.58 | 4.22 | 2.91 | forum +8.2, bao +5.9 | 5 | cao về sự đồng thuận và phù hợp trong công tác nhân |
| 97 | . _ nhiên , | 4 | 10.23 | 0.60 | 0.18 | social-post +5.5, forum +5.1 | 4 | chiến thắng lịch sử . tuy nhiên , đến nay , đội |
| 98 | . điều này | 3 | 10.10 | 0.41 | 0.06 | social-post +6.0, bao +4.6 | 4 | mua , nhắc đến . điều này cho thấy sức sống lâu |
| 99 | không chỉ là | 3 | 9.91 | 0.45 | 0.02 | social-post +6.9, blog +4.7 | 5 | phong . nơi đây không chỉ là điểm mua sắm hoa tươi |
| 100 | . hãy _ | 3 | 9.84 | 0.39 | 0.03 | forum +6.1, social-post +5.6 | 4 | điều quan trọng nhất . hãy dành thời gian để yêu thương |
| 101 | _ . hãy | 3 | 9.38 | 0.34 | 0.04 | social-post +6.4, forum +4.8 | 5 | vì đã làm chị buồn . hãy tha thứ anh , chị |
| 102 | _ nhiên , | 3 | 9.34 | 0.76 | 0.32 | forum +6.1, social-post +5.0 | 4 | tuy nhiên , tiền vệ người brazil đã chính thức ra mắt |
| 103 | là một _ | 3 | 9.18 | 0.69 | 0.28 | social-post +7.8, forum +3.3 | 5 | - quốc thái là một nghệ sĩ đa tài , có khả |
| 104 | có thể _ | 3 | 9.17 | 1.20 | 0.64 | social-post +6.8, forum +6.0 | 5 | dài , chúng ta có thể châm chước một cách hợp lý |
| 105 | _ hơn . | 3 | 8.99 | 0.51 | 0.17 | social-post +5.6, forum +4.8 | 5 | , khiến trẻ em vui tươi hơn . tình cảnh đã được |
| 106 | _ mà còn | 3 | 8.88 | 0.30 | 0.04 | social-post +6.8, blog +3.7 | 4 | chỉ bình nhưỡng sục sôi tức giận mà còn khiến moscow và |
| 107 | và sự _ | 3 | 8.84 | 0.30 | 0.03 | social-post +4.9, forum +4.7 | 4 | cần thêm thông tin và sự hỗ trợ để tiến hành dự |
| 108 | : " _ | 3 | 8.83 | 0.31 | 0.05 | social-post +6.5, blog +2.9 | 4 | bản tin ngắn gọn : " vấn đề thu phí duy tu |
| 109 | sự _ và | 3 | 8.76 | 0.30 | 0.04 | social-post +4.9, forum +4.4 | 4 | vực này thể hiện sự phong phú và tài năng đa dạng |
| 110 | _ " _ " | 4 | 8.75 | 0.37 | 0.09 | social-post +8.1, blog +2.5 | 4 | họ càng có cớ giận " giáo sư " wenger khi biết |
| 111 | _ không chỉ | 3 | 8.74 | 0.29 | 0.03 | social-post +6.8, blog +3.9 | 4 | những món ngon , ngon miệng không chỉ làm vừa bụng mà |
| 112 | " _ " _ | 4 | 8.66 | 0.35 | 0.08 | social-post +7.9, bao +2.5 | 4 | có cớ giận " giáo sư " wenger khi biết welbeck chấn |
| 113 | _ rõ _ | 3 | 8.64 | 0.30 | 0.04 | social-post +6.2, forum +4.0 | 4 | , người dân không nắm rõ nguồn gốc , cán bộ phải |
| 114 | . đây là | 3 | 8.64 | 0.47 | 0.16 | social-post +6.2, bao +4.3 | 4 | mượn sổ hộ khẩu . đây là rào cản không mong muốn |
| 115 | bạn có thể | 3 | 8.59 | 0.33 | 0.07 | social-post +4.9, forum +4.9 | 5 | sự hấp dẫn . bạn có thể thay đổi nội dung theo |
| 116 | , đặc biệt | 3 | 8.52 | 0.45 | 0.15 | social-post +7.3, forum +2.7 | 5 | còn không rõ ràng , đặc biệt là chi phí . cần |
| 117 | , mà còn | 3 | 8.41 | 0.30 | 0.02 | social-post +6.6, blog +3.8 | 5 | theo hướng đúng đắn , mà còn góp phần nâng cao các |
| 118 | . cảm _ | 3 | 8.31 | 0.27 | 0.03 | social-post +6.1, forum +3.6 | 5 | thành viên trong clb . cảm ơn các em rất nhiều vì |
| 119 | thể hiện sự | 3 | 8.29 | 0.27 | 0.02 | social-post +4.5, blog +3.5 | 4 | các lĩnh vực này thể hiện sự phong phú và tài năng |
| 120 | và _ . | 3 | 8.20 | 0.87 | 0.45 | blog +6.2, forum +4.5 | 4 | lên ban chỉ đạo thi thpt quốc gia và thanh tra . |

## Human n-grams

| # | ngram | n | z | rate/1k LLM | rate/1k human | top registers (z) | gens | context |
|---:|---|---:|---:|---:|---:|---|---:|---|
| 121 | thì | 1 | -36.05 | 1.54 | 5.69 | social-post -22.7, forum -19.0 | 5 | ' bước đầu mãi ' thì khi nào mới tới ' bước |
| 122 | cái | 1 | -20.58 | 0.83 | 2.36 | blog -10.5, social-post -10.4 | 4 | thời gian để yêu thương và gắn kết với con cái . |
| 123 | ở | 1 | -20.44 | 2.16 | 4.24 | social-post -15.1, bao -8.3 | 4 | mới và sửa chữa nhà ở , đang chờ được hưởng chính |
| 124 | cũng | 1 | -17.43 | 3.19 | 5.15 | forum -12.3, bao -8.1 | 4 | dù không muốn nhưng tôi cũng không thể bỏ con được nên |
| 125 | đi | 1 | -14.92 | 2.37 | 3.82 | social-post -9.6, forum -8.7 | 4 | ngộ ở đó không tốt nên chị đành phải đi về . |
| 126 | cho | 1 | -14.68 | 5.42 | 7.39 | ke -8.5, social-post -8.2 | 4 | bé tỉnh dậy , mình cho bé một phần thực phẩm đã |
| 127 | làm | 1 | -14.67 | 2.71 | 4.21 | forum -8.2, social-post -7.8 | 4 | bé một phần thực phẩm đã được làm mềm vào miệng . |
| 128 | mình | 1 | -14.43 | 4.04 | 5.75 | forum -17.2, blog -4.6 | 4 | khi bé tỉnh dậy , mình cho bé một phần thực phẩm |
| 129 | rồi | 1 | -13.66 | 1.01 | 1.96 | social-post -8.4, forum -7.8 | 4 | bản tin : " rồi lửa bùng lên " là tác phẩm |
| 130 | ra | 1 | -13.44 | 2.99 | 4.39 | social-post -8.6, forum -6.3 | 4 | người brazil đã chính thức ra mắt barcelona trong buổi tập chiều |
| 131 | lúc | 1 | -13.18 | 0.71 | 1.50 | social-post -7.2, forum -6.6 | 4 | xe cuốc va đầu trong lúc làm việc tại công trình lắp |
| 132 | năm | 1 | -13.18 | 1.64 | 2.72 | social-post -9.8, blog -6.1 | 4 | trên hanoinet , vừa tròn năm ngày cưới , cùng nhau vui |
| 133 | nào | 1 | -13.02 | 1.32 | 2.31 | forum -8.4, social-post -6.8 | 4 | đầu mãi ' thì khi nào mới tới ' bước giữa '? |
| 134 | gì | 1 | -12.66 | 1.19 | 2.10 | forum -10.3, blog -5.3 | 4 | , không còn mơ màng gì . mặc dù khó khăn , |
| 135 | trên | 1 | -12.46 | 1.73 | 2.76 | social-post -10.0, bao -6.0 | 4 | ), bạn của tác giả trên hanoinet , vừa tròn năm ngày |
| 136 | chứ | 1 | -12.22 | 0.21 | 0.71 | forum -6.7, social-post -6.6 | 4 | pha loãng nước thải , chứ không phải là " xử lý |
| 137 | ông | 1 | -12.20 | 1.68 | 2.67 | social-post -10.2, forum -7.2 | 4 | ông diện cho biết , các dự án bot đã góp phần |
| 138 | nhà | 1 | -12.15 | 2.33 | 3.45 | forum -7.2, social-post -5.4 | 4 | quảng ninh trong bối cảnh ngân sách nhà nước hạn chế . |
| 139 | mấy | 1 | -12.13 | 0.26 | 0.77 | social-post -7.5, forum -5.4 | 4 | thành tích sân khách không mấy ấn tượng , ảnh hưởng đến |
| 140 | chẳng | 1 | -11.90 | 0.22 | 0.71 | forum -7.5, social-post -6.3 | 4 | bên ngoài sân cỏ , chẳng hạn như tin đồn chuyển nhượng |
| 141 | tới | 1 | -11.81 | 0.55 | 1.18 | social-post -8.0, blog -6.3 | 4 | đầu mãi ' thì khi nào mới tới ' bước giữa '? |
| 142 | đâu | 1 | -11.36 | 0.37 | 0.90 | forum -7.2, social-post -7.2 | 4 | các ông lãnh đạo ở đâu , nó bán hết nhà cửa |
| 143 | nước | 1 | -10.87 | 1.83 | 2.72 | social-post -8.7, forum -5.1 | 4 | quảng ninh trong bối cảnh ngân sách nhà nước hạn chế . |
| 144 | anh | 1 | -10.65 | 2.56 | 3.56 | forum -8.2, blog -7.3 | 4 | có thời gian rảnh , anh ấy thà dành cho những niềm |
| 145 | lấy | 1 | -10.58 | 0.30 | 0.75 | forum -6.1, social-post -5.6 | 4 | bị dẫn về nhà kêu lấy đại một cây kéo là cây |
| 146 | lắm | 1 | -10.34 | 0.25 | 0.66 | forum -6.9, ke -4.5 | 4 | nhiều điểm chung thì khó lắm . khi đi mua sắm , |
| 147 | cứ | 1 | -10.01 | 0.52 | 1.02 | forum -8.4, bao -4.1 | 4 | sự rất khó . lại cứ hỏi ' bước đầu mãi ' |
| 148 | vậy | 1 | -9.95 | 0.84 | 1.44 | social-post -9.1, bao -3.4 | 4 | sở tuyến dưới . vì vậy , cần đào tạo chuyên sâu |
| 149 | giờ | 1 | -9.91 | 0.97 | 1.59 | forum -7.3, social-post -5.3 | 4 | barcelona trong buổi tập chiều ngày / theo giờ địa phương . |
| 150 | cả | 1 | -9.70 | 1.74 | 2.50 | social-post -7.0, forum -4.5 | 4 | , kế thừa ưu điểm từ cả hai nền văn hóa . |
| 151 | hết | 1 | -9.56 | 0.56 | 1.04 | social-post -7.6, forum -4.0 | 4 | hầu hết thời gian sẽ được dùng để chăm sóc các kênh |
| 152 | tháng | 1 | -9.43 | 0.65 | 1.15 | social-post -7.5, ke -3.9 | 4 | mình mới mua nhà được tháng thì vợ mình bị tai nạn |
| 153 | đấy | 1 | -8.83 | 0.14 | 0.42 | social-post -7.4, forum -3.9 | 4 | x : chị cho em đấy , nhưng nếu em không đủ |
| 154 | vn | 1 | -8.62 | 0.33 | 0.67 | social-post -6.7, bao -3.4 | 4 | khắc đẹp nhất tại bongda h . vn ! *( từ )* |
| 155 | sao | 1 | -8.56 | 0.81 | 1.30 | forum -5.8, social-post -4.5 | 4 | chợ . cuộc đời đầy sao một ngày qua đi , để |
| 156 | k | 1 | -8.53 | 0.12 | 0.38 | social-post -7.4, social-comment -5.1 | 4 | rất mến lớp mình thuộc k . chúng tôi gắn bó , |
| 157 | nhất là | 2 | -8.46 | 0.13 | 0.38 | social-post -5.2, blog -4.3 | 4 | ngưỡng của nhiều người , nhất là những đối tượng tài chính |
| 158 | thôi | 1 | -8.23 | 0.46 | 0.83 | forum -6.4, social-post -4.7 | 4 | người không thích dùng thì thôi , không ép buộc . mục |
| 159 | ít | 1 | -7.79 | 0.31 | 0.60 | forum -4.8, social-post -4.3 | 4 | đến người khác , nhưng ít ai để ý đến cảm xúc |
| 160 | nguyễn | 1 | -7.74 | 0.40 | 0.72 | social-post -5.9, blog -4.8 | 4 | đầu mạnh mẽ , đại biểu nguyễn anh sơn chia sẻ . |
| 161 | mỹ | 1 | -7.59 | 0.45 | 0.79 | social-post -5.8, blog -3.7 | 4 | nhân lê hoàng khang ( mỹ hòa ) bị cần cẩu xe |
| 162 | chả | 1 | -7.47 | 0.06 | 0.24 | social-post -4.4, blog -2.6 | 4 | ta ? ơ hay , chả lẽ một phương tiện di chuyển |
| 163 | xong | 1 | -7.22 | 0.16 | 0.38 | forum -4.2, social-post -4.2 | 4 | sau khi khắc phục xong , các trang thiết bị sẽ được |
| 164 | thì cũng | 2 | -6.93 | 0.04 | 0.18 | social-post -4.3, forum -4.0 | 4 | và nếu có vào quán thì cũng chỉ chọn những quán phục |
| 165 | kia | 1 | -6.52 | 0.17 | 0.37 | forum -4.4, social-post -2.7 | 4 | bản tin : *" trước kia con ngủ ngon từ tối đến |
| 166 | cái gì | 2 | -6.11 | 0.04 | 0.15 | blog -3.5, forum -3.3 | 4 | chúng ta được trao làm cái gì , chúng ta ráng hoàn |
| 167 | trần | 1 | -5.89 | 0.19 | 0.36 | social-post -4.4, blog -2.8 | 4 | do trần chí ghen tuông , đã đến phòng trọ nơi vợ |
| 168 | này thì | 2 | -5.85 | 0.02 | 0.12 | social-post -3.9, forum -2.7 | 4 | , khi bán lại sau này thì lại phải chuyển tên một |
| 169 | . mà | 2 | -5.80 | 0.02 | 0.12 | social-post -3.4, forum -2.8 | 4 | các phương tiện truyền thông . mà còn kiểm soát nội dung |
| 170 | thì phải | 2 | -5.55 | 0.04 | 0.14 | social-post -3.1, forum -2.6 | 4 | lợi của công dân – thì phải xử lý nghiêm minh . |
| 171 | m | 1 | -5.37 | 0.17 | 0.32 | social-post -4.0, bao -3.0 | 4 | tbktsg ) - nhu cầu m & a tăng cao nhưng hoạt |
| 172 | chưa | 1 | -4.94 | 1.17 | 1.46 | forum -4.8, bao -2.3 | 4 | sử bóng đá việt nam chưa từng có điều này , nhưng |

## Document features

| # | feature | LLM median | human median | Cliff's d | registers (largest d) | gens |
|---:|---|---:|---:|---:|---|---:|
| 173 | para_count | 1.00 | 1.00 | +0.35 | bao +0.48; social-post +0.45 | 5 |
| 174 | sent_len_mean | 20.75 | 26.00 | -0.29 | social-comment -0.44; ke -0.32 | 5 |
| 175 | colons_per_sent | 0.00 | 0.00 | +0.14 | bao +0.25; ke +0.19 | 4 |
| 176 | exclaim_per_sent | 0.00 | 0.00 | +0.13 | social-post +0.32; social-comment +0.14 | 5 |
| 177 | latin_per_100 | 13.46 | 14.77 | -0.12 | social-comment -0.28; forum -0.16 | 4 |
| 178 | sents_per_para | 2.00 | 2.00 | -0.11 | social-comment +0.43; social-post -0.26 | 3 |
| 179 | emoji_per_100 | 0.00 | 0.00 | +0.10 | social-post +0.25; forum +0.07 | 5 |
| 180 | pron_ban_per_100 | 0.00 | 0.00 | +0.08 | social-post +0.16; forum +0.10 | 5 |
| 181 | dashes_per_sent | 0.00 | 0.00 | +0.08 | social-post +0.22; blog +0.08 | 4 |
| 182 | pron_minh_per_100 | 0.00 | 0.00 | -0.06 | forum -0.28; ke +0.05 | 5 |
| 183 | bullet_line_rate | 0.00 | 0.00 | +0.06 | social-post +0.21; ke -0.02 | 4 |
| 184 | abbrev_per_100 | 0.00 | 0.00 | -0.06 | social-comment -0.19; social-post -0.15 | 4 |
| 185 | closes_cta | 0.00 | 0.00 | +0.05 | social-post +0.15; blog +0.07 | 5 |
| 186 | pron_anh_per_100 | 0.00 | 0.00 | -0.04 | forum -0.08; blog -0.06 | 5 |
| 187 | commas_per_sent | 1.00 | 1.00 | -0.04 | bao -0.19; social-comment +0.16 | 4 |
| 188 | pron_toi_per_100 | 0.00 | 0.00 | -0.03 | blog -0.10; forum -0.05 | 3 |
| 189 | semicolons_per_sent | 0.00 | 0.00 | -0.03 | social-post -0.07; ke -0.05 | 4 |
| 190 | pron_chung_ta_per_100 | 0.00 | 0.00 | +0.03 | social-post +0.10; blog +0.02 | 5 |
| 191 | pron_em_per_100 | 0.00 | 0.00 | -0.03 | forum -0.06; social-post -0.04 | 4 |
| 192 | opens_address | 0.00 | 0.00 | +0.02 | forum +0.07; social-post +0.02 | 4 |
| 193 | pron_chi_per_100 | 0.00 | 0.00 | -0.02 | forum -0.03; social-post -0.02 | 5 |
| 194 | particle_per_100 | 0.00 | 0.00 | -0.02 | forum -0.07; ke -0.01 | 4 |
| 195 | pron_moi_nguoi_per_100 | 0.00 | 0.00 | +0.02 | social-post +0.03; ke +0.03 | 5 |
| 196 | pron_ta_per_100 | 0.00 | 0.00 | +0.01 | social-post +0.08; ke -0.06 | 4 |
| 197 | qmark_per_sent | 0.00 | 0.00 | +0.01 | social-post +0.08; forum -0.04 | 3 |
| 198 | pron_cac_ban_per_100 | 0.00 | 0.00 | +0.01 | social-post +0.01; ke +0.01 | 4 |
| 199 | sent_len_sd | 5.93 | 6.00 | +0.01 | social-comment +0.41; social-post -0.27 | 3 |
| 200 | summary_opener | 0.00 | 0.00 | -0.01 | social-comment -0.02; forum -0.01 | 5 |
| 201 | repeat_letter_per_100 | 0.00 | 0.00 | -0.00 | forum -0.01; social-post -0.00 | 5 |
| 202 | pron_to_per_100 | 0.00 | 0.00 | -0.00 | forum -0.01; ke -0.00 | 4 |
| 203 | pron_tui_per_100 | 0.00 | 0.00 | -0.00 | social-post -0.01; social-comment -0.00 | 5 |

