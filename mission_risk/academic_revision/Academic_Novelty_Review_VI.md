# Phản biện học thuật và tính mới

## Kết luận của người phản biện

Nếu áp dụng chuẩn rất chọn lọc, tôi không đề nghị chấp nhận ngay bản trước. Khuyến nghị là sửa lớn về đóng góp khoa học. “Đóng gói đủ hồ sơ để nộp” không đồng nghĩa “đã chứng minh tính mới đủ mạnh”. Tôi đã dùng hai khái niệm này quá gần nhau ở phần trả lời trước.

Bản trước có một bảng kết quả (Table 1, trang 4) nhưng không có đồ thị. Thiếu hình làm phần giải thích khó theo dõi, song đó không phải lý do học thuật chính để từ chối. Thêm hình cũng không biến một phép áp dụng kỹ thuật cũ thành phương pháp mới.

Không có dữ liệu về quyết định biên tập cho phép gán xác suất “1/1000” hay tự nhận vị thế giáo sư thuộc nhóm đó. Nhận xét dưới đây dùng tiêu chuẩn phản biện chặt, không dùng xác suất chấp nhận tưởng tượng.

## 1. Những phần không thể bảo vệ như đóng góp mới

| Nội dung của bản trước | Phản biện mạnh nhất | Kết luận |
|---|---|---|
| Cùng tỷ lệ PASS nhưng khác rủi ro | Quan sát Bernoulli bị gộp không xác định duy nhất hỗn hợp là vấn đề nhận dạng đã biết | Không phải phát hiện thống kê mới |
| Tính cận trên tập tương thích | Là áp dụng quy hoạch phân tuyến tính và suy luận theo tập | Không phải thuật toán tối ưu mới |
| Hoeffding và chia alpha | Là bất đẳng thức và lập luận hợp xác suất tiêu chuẩn | Bảo đảm đúng giả định, không tạo tính mới riêng |
| Chọn audit để phân biệt hai mô hình | Thiết kế phân biệt mô hình có nền tảng lâu đời | Heuristic không được gọi là phương pháp tối ưu mới |
| Khoảng tin cậy sai khi thiếu mô hình thật | Hệ quả của sai dạng mô hình là điều đã biết | Một ví dụ số đơn lẻ chưa đủ |
| Thay đổi thời lượng kiểm tra | NIST đã hướng dẫn thay đổi thời gian chạy để tăng khả năng phân biệt; ý tưởng chung không mới | Chỉ bảo vệ kết quả cụ thể trong catalog reset đang xét |
| Chạy nhiều lần mô phỏng | Tăng bằng chứng về triển khai trong mô hình | Không làm tăng tính mới của câu hỏi |

Các nền tảng được đối chiếu trực tiếp trong bản sửa: burn-in hướng đến độ tin cậy nhiệm vụ; thiết kế phân biệt mô hình; Charnes–Cooper; Hoeffding; virtual age; nhận dạng mô hình lớp ẩn; Bayesian burn-in dưới bất định. Đối chiếu bổ sung Safaei–Taghipour (2024, DOI 10.1016/j.ress.2024.109942) cho thấy tích hợp burn-in, quần thể không đồng nhất và ràng buộc an toàn đã có. NIST, mục 8.3.1.2, cũng đã hướng dẫn thay đổi thời lượng kiểm tra khi cần tăng khả năng phân biệt. Vì vậy không được quảng bá “thay đổi thời gian chạy” như một ý tưởng mới chung. Đóng góp phải nằm ở chứng minh cơ chế nhập nhằng cụ thể và phép sửa thiết kế có điều kiện. Đây là rà soát có mục tiêu, không phải tuyên bố đã tìm hết tài liệu.

## 2. Phản biện ngược: những lời phê bình nào không đủ để bác bỏ toàn bộ hướng nghiên cứu?

**“Không có controller thật nên không thể xuất bản.”** Không đúng với một kết quả toán và tính toán được giới hạn rõ. Có thể bác bỏ tuyên bố về thiết bị thật, nhưng không bác bỏ một phản ví dụ đại số đúng chỉ vì không có phần cứng.

**“Tất cả chỉ là ví dụ được cố ý chọn.”** Đúng một phần: các luật được hiệu chỉnh để có cùng xác suất qua bài kiểm tra mục tiêu. Vì thế bài không chứng minh mức phổ biến trong công nghiệp. Tuy nhiên, một bảo đảm đồng đều trên lớp mô hình phải xử lý cả những điểm được phép này. Bản sửa thay ví dụ đơn lẻ bằng một họ tham số, đồng thời không gọi đó là bằng chứng về tình huống điển hình.

**“Mô hình thiếu thì kết luận sai là đương nhiên.”** Đây là phản biện mạnh và hợp lý đối với bản trước. Bản sửa phải trả lời câu hỏi tiếp theo: khi đã đưa cơ chế thiếu vào catalog, quyết định có xác định được không? Kết quả mới cho thấy vẫn có một chế độ không nhận dạng được, ngay trong catalog bốn lớp đúng.

**“Bayesian có thể chọn một cơ chế và giải quyết vấn đề.”** Một prior có thể quyết định cơ chế được ưu tiên. Nhưng khi hai likelihood trùng nhau, ưu tiên đó không phải thông tin phân biệt mới từ các quan sát đang xét. Bài không phủ nhận quyết định dựa trên prior; nó phải tách kết luận nhờ prior khỏi kết luận được dữ liệu xác định.

**“Cứ theo dõi mission trực tiếp.”** Đây là đối chứng bắt buộc khi khả thi, không phải chi tiết có thể bỏ qua. Trong benchmark cũ, direct follow-up tốt hơn audit được chọn ở hai cấu hình gần ngưỡng. Bản sửa giữ kết quả bất lợi này và không quảng bá audit như giải pháp thay thế phổ quát.

**“Có thêm phép thử là sẽ nhận dạng được.”** Không đúng nói chung. Điều cần thêm là một tương phản quan sát độc lập, không chỉ một tên lịch kiểm tra mới. Trong chế độ không mất thời gian reset, thêm cách chia phiên nhưng giữ nguyên tổng thời gian chạy không tạo tương phản giữa hai lớp đang gây nhập nhằng.

## 3. Phần được xây thêm để sửa đúng điểm yếu

### Họ tương đương và hướng sai lệch

Với Weibull shape khác 1, độ tin cậy qua bài kiểm tra mục tiêu được hiệu chỉnh chung. Với mỗi audit chia đều theo ngân sách đã định nghĩa, tồn tại một hỗn hợp trong catalog giả định có cùng hai xác suất PASS như quần thể giữ tuổi qua reset. Tuy nhiên, rủi ro mission khác nhau.

- Shape lớn hơn 1: bỏ cơ chế giữ tuổi có thể làm rủi ro bị đánh giá thấp.
- Shape nhỏ hơn 1: hướng sai lệch đảo lại; có thể đánh giá quá cao rủi ro và loại nhầm.
- Shape bằng 1: trong họ đang xây dựng, hai luật lỗi trùng nhau; công thức tỷ lệ hỗn hợp dạng thương không áp dụng vì mẫu số bằng 0.
- Nếu mission bằng 0 hoặc không có quần thể có khả năng lỗi, khoảng cách rủi ro mất ý nghĩa; các trường hợp suy biến này không thuộc mệnh đề nghiêm ngặt.
- Khoảng cách có thể cực nhỏ. Một khác biệt tồn tại về toán học không tự động tạo ý nghĩa vận hành.

Các bất đẳng thức được chứng minh bằng thứ tự của các hàm mũ và tính lồi/lõm. Kiểm tra 14.400 tổ hợp chỉ là xác minh số bổ sung, không thay cho chứng minh.

### Giới hạn của quyết định có kiểm soát cả hai loại sai

Với hai thế giới có cùng luật quan sát nhưng quyết định đúng trái ngược, một quy trình muốn đồng thời kiểm soát chấp nhận nhầm và loại nhầm ở mức 5% phải để ít nhất 90% kết quả không được quyết định dưới luật chung đó.

Điều kiện “cả hai loại sai” là thiết yếu. Nếu chỉ kiểm soát chấp nhận nhầm, quy tắc luôn loại bỏ là một phản ví dụ đối với kết luận 90%. Bản sửa nói rõ điều kiện này, không gọi sự thận trọng đơn thuần là đóng góp mới.

### Catalog đúng vẫn có thể không đủ

Bổ sung lớp Weibull giữ tuổi, thành bốn lớp. Với tổng thời gian chạy không đổi và reset không tốn thời gian, exponential và Weibull giữ tuổi có cùng xác suất PASS ở mọi cách chia phiên thuộc giao thức quan sát đang xét. Hạng ma trận thiếu một chiều và khoảng rủi ro không co về điểm ngay cả khi biết chính xác xác suất.

Trong ví dụ đã chạy, khoảng rủi ro chính xác là [8,3333%; 11,0677%], rộng 2,7344 điểm phần trăm. Ngưỡng 9,375% vẫn nằm bên trong.

### Khôi phục thông tin bằng thay đổi phơi nhiễm

Một bài chạy liên tục 30 đơn vị thời gian bổ sung một tương phản khác. Trong catalog bốn lớp đã quy định, thiết kế này khôi phục hạng đầy đủ. Hai chương trình có hạng đầy đủ vẫn khác nhau về độ chính xác hữu hạn mẫu.

Tất cả chương trình quy hoạch được so ở ngân sách thời gian 180n; chương trình đa dạng hóa dùng số đơn vị khác, nên không được tuyên bố tối ưu tiền bạc khi chưa có chi phí chuẩn bị từng đơn vị.

Cận quy hoạch được đặt tâm tại xác suất quần thể, và kiểm tra Clopper–Pearson dùng số đếm kỳ vọng được làm tròn. Đây không phải thí nghiệm Monte Carlo về công suất hay tỷ lệ quyết định. Bản sửa không được biến các hình quy hoạch này thành “kết quả thực nghiệm” theo nghĩa lấy mẫu ngẫu nhiên.

## 4. Điều gì vẫn chưa được chứng minh?

1. Chưa chứng minh tính ưu việt của một thuật toán adaptive; kết quả đang chống lại tuyên bố đó.
2. Chưa chứng minh tối ưu số mẫu, thời gian hay chi phí. Một điều kiện hạng không phải chứng chỉ thiết kế tối ưu.
3. Chưa ước lượng mức thường gặp của họ tương đương trong dữ liệu công nghiệp.
4. Chưa xử lý toàn bộ họ hazard liên tục chưa biết, tương quan giữa các đơn vị, sai số phát hiện hoặc thay đổi môi trường.
5. Chưa chứng minh rằng kết quả dạng tương tự không có trong mọi công trình trước. Vì vậy không dùng các từ “first”, “unprecedented” hoặc “new general framework”.
6. Chưa thực hiện đối chiếu mọi quyết định Bayesian. Điều này không phá phản ví dụ likelihood trùng nhau, nhưng hạn chế mọi tuyên bố về hiệu quả thuật toán.
7. Bảo đảm trong catalog không tự trở thành bảo đảm trước sai dạng mô hình.
8. Điều kiện matrix rank dựa vào luật thành phần đã biết. Nếu các luật cũng phải ước lượng, bài toán nhận dạng và suy luận khác đi.
9. Khôi phục nhận dạng ở ba chương trình được xét không có nghĩa mọi thiết kế có biến thiên thời gian đều tốt.
10. Đồ thị, kiểm thử đạt và một gói hồ sơ đủ file không phải chứng nhận đóng góp xứng đáng với một tạp chí rất chọn lọc.

## 5. Nhận xét về hình và bảng

Bản sửa có bốn hình và ba bảng:

- Hình 1: PASS giữ nguyên trong khi rủi ro thay đổi.
- Hình 2: đối chứng mạnh cho thấy selected audit không hơn fixed12, và direct follow-up tốt hơn ở hai cấu hình.
- Hình 3: tăng mẫu có thể làm kết luận sai dạng mô hình tự tin hơn.
- Hình 4: phân biệt thiếu nhận dạng với thiếu độ chính xác, và minh họa tác dụng của đa dạng hóa phơi nhiễm.
- Bảng 1: tách nền tảng cũ khỏi đóng góp hẹp.
- Bảng 2: giữ nguyên kết quả Monte Carlo đã kiểm chứng.
- Bảng 3: so sánh catalog mở rộng theo hạng, điều kiện và cận rủi ro.

Hình không nhằm trang trí hoặc tạo cảm giác nhiều kết quả. Mỗi hình phải trả lời một phản biện cụ thể. Dữ liệu quy hoạch và dữ liệu Monte Carlo được gắn nhãn khác nhau.

## 6. Quyết định học thuật cuối

**Bản trước: không đề nghị chấp nhận; cần sửa lớn về tính mới và lập luận.**

**Bản sửa: có luận điểm hẹp, rõ và có thể kiểm chứng hơn, nhưng chưa có cơ sở để hứa rằng một tạp chí cực kỳ chọn lọc sẽ chấp nhận.** Điều đáng bảo vệ là họ tương đương gắn với reset, phân loại hướng sai lệch, chế độ không nhận dạng dù catalog đã đúng, và điều kiện thay đổi quan sát có thể khôi phục thông tin trong mô hình xét.

Nếu biên tập yêu cầu một phương pháp tối ưu tổng quát mới, bài vẫn chưa đáp ứng. Nếu tạp chí chấp nhận một nghiên cứu lý thuyết–tính toán chỉ ra giới hạn của quyết định nghiệm thu và một cách sửa thiết kế có điều kiện, bản sửa có cơ sở để đưa vào bình duyệt. Đây là đánh giá có điều kiện theo loại đóng góp, không phải xác suất chấp nhận.

Tác giả nên nộp bài như một nghiên cứu về giới hạn suy luận và thiết kế quan sát, không như bằng chứng về controller, một thuật toán adaptive vượt trội, hoặc một định lý nhận dạng mới cho mọi mô hình hỗn hợp.

