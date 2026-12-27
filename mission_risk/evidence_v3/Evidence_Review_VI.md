# Dữ liệu mở rộng, phản biện và mức kết luận có thể bảo vệ

## Kết luận từ đợt bổ sung

Đã tăng bằng chứng thực thi, nhưng dữ liệu mô phỏng không thể tự xác nhận ưu tiên tính mới. Phần mới bổ sung cho phép đánh giá công suất quyết định dưới lấy mẫu, độ nhạy với khoảng tin cậy, giới hạn khi giả định sai và sai số Monte Carlo. Không có dữ liệu controller hay EtherCAT thật.

## 1. Kế hoạch được cố định trước khi xem kết quả

- 90 quần thể trong catalog: 5 Weibull shape, 3 mức hazard hiệu chỉnh, 2 thời lượng mission và 3 hỗn hợp.
- 12 quần thể stress: 3 cơ chế reset trung gian bị bỏ sót, 3 mức tương quan trong batch và 6 sai lệch luật thành phần.
- Ba cỡ mẫu cơ sở: 1.000, 10.000 và 100.000; 10.000 lần lặp mỗi cấu hình, chia 10 khối seed.
- Ba thiết kế kiểm tra, hai cách lập khoảng và đối chứng theo dõi mission trực tiếp; ngân sách thời gian 180n.
- Ngưỡng bằng rủi ro thật cộng {-0,005;0;+0,005}, xác định trước khi lấy mẫu. Đây là độ khó benchmark, không phải chuẩn nghiệm thu công nghiệp.

Protocol đã được đóng băng cục bộ và có SHA256; không gọi là đăng ký nghiên cứu công khai. Có 3,06 triệu lần lặp cấu hình, tạo 21,42 triệu lượt đánh giá phương pháp. Các lượt dùng chung count không phải bằng chứng độc lập. Giữ toàn bộ 102 file NPZ chứa số đếm nguyên, khoảng 42 MB nén, cùng seed, metadata và mã tái tạo.

Ở xác suất 50%, 10.000 lần lặp cho khoảng Monte Carlo điểm khoảng [49,015%;50,985%]. Độ chính xác gần ±0,985 điểm phần trăm này không phải khoảng đồng thời cho mọi so sánh.

## 2. Đối chứng mạnh làm kết luận hẹp hơn

Cấu hình giữ tuổi qua reset có rủi ro 11,0677%, ngưỡng 10,5677%; bảng ghi phần trăm loại đúng quần thể vượt ngưỡng, dùng Clopper–Pearson:

| n cơ sở | Chia phiên, reset không tốn thời gian | Chia phiên, reset tốn 1 đơn vị | Thay đổi thời lượng | Theo dõi mission |
|---:|---:|---:|---:|---:|
| 1,000 | 0.01 | 0.01 | 0.41 | 6.54 |
| 10,000 | 0.00 | 0.02 | 4.99 | 33.05 |
| 100,000 | 0.00 | 0.22 | 85.57 | 99.81 |

Ở n=100.000, khoảng Monte Carlo điểm của phương án thay đổi thời lượng là [84,87%;86,25%]; của theo dõi trực tiếp là [99,70%;99,89%]. Dùng Hoeffding thay cho Clopper–Pearson, phương án thay đổi thời lượng không ra quyết định đúng ở cấu hình hẹp ngưỡng này. Vì vậy không được gộp lợi ích của thiết kế với lợi ích do khoảng tin cậy ít bảo thủ hơn.

Trên 180 tương phản ở n=100.000, lợi thế của phương án thay đổi thời lượng so với chia phiên có overhead nằm trong [-9,10;+99,90] điểm phần trăm, và so với theo dõi mission trong [-97,56;+0,06] điểm. Có trường hợp cải thiện lớn và có trường hợp kém hơn. Không thể bảo vệ tuyên bố tối ưu chung.

Một kiểm tra bổ sung dùng Hoeffding cho chênh lệch chỉ báo bị chặn trong [-1,1], hợp xác suất trên toàn bộ 3.672 tương phản, cho sai số Monte Carlo đồng thời 95% khoảng ±4,88 điểm phần trăm. Đây là kiểm tra độ chính xác của các trung bình mô phỏng, không phải bảo đảm rủi ro vận hành. Các cải thiện rất nhỏ không đủ để gọi là thắng đối chứng.

## 3. Kiểm tra độ tin cậy và kết quả bất lợi

Trong mô hình đúng, cận trên Monte Carlo đồng thời cho mọi hàng chấp nhận nhầm không vượt 3,67%. Điều này chỉ áp dụng trên lưới đã nêu. Bảo đảm toán học vẫn phụ thuộc giả định, không được suy rộng từ tần suất mô phỏng sang mọi mô hình.

Độ phủ thực nghiệm thấp nhất là 94,41% trong 10.000 lần lặp của một cấu hình. Một khoảng Monte Carlo điểm có thể lệch khỏi 95% khi xem nhiều cấu hình; phải xét tính đa bội và lập luận độ phủ chính xác, không kết luận rằng mọi cấu hình đều đã được thực nghiệm xác nhận đạt ít nhất 95%. Đã giữ nguyên giá trị thấp này.

Khi n=100.000:

- Bỏ sót mức giữ tuổi trung gian: độ phủ của thay đổi thời lượng với Clopper–Pearson thấp nhất 5,50%.
- Dùng sai luật thành phần: độ phủ tương ứng có thể chỉ 2,93%.
- Có tương quan trong batch: theo dõi mission trực tiếp cũng có thể chỉ đạt độ phủ 4,93%, và chấp nhận nhầm lên 44,69%.

Thêm mẫu không sửa được sai giả định. Mở rộng catalog cũng không đồng nghĩa đã kiểm định catalog. Khi sai cơ chế hoặc sai độc lập, cần dữ liệu hiệu chỉnh riêng, giới hạn lớp mô hình hợp lý hoặc quy tắc giữ quyết định chưa xác định; chưa có bảo đảm phổ quát cho các tình huống này.

Đã đối chiếu 1.224 cặp cận trên những số đếm được lấy mẫu với một cách giải LP độc lập; sai khác tối đa 6,25e-16. Đã tái tạo nguyên vẹn các mảng số đếm cho 6 case đại diện. Kiểm tra này xác nhận việc thực thi, không xác nhận mô hình vật lý.

## 4. Đối chiếu tính mới phát hiện một tiền lệ gần

Nguồn công khai của Nafisah, Manshi và Kayid, ngày 7/12/2026, DOI 10.17632/43whfyhkxd.1, mô tả kiểm chứng độ tin cậy minimax dưới hỗn hợp cơ chế lỗi chưa chắc chắn. Mô tả đã có partial identification, kiểm tra một/hai mức stress, kiểm soát producer/consumer risk và bất định thời gian. Đây là nguồn tác giả công bố, không phải kết luận của người phản biện rằng hai công trình có cùng định lý.

Trang mô tả và danh mục phụ lục ZIP đã được kiểm tra. Hai thao tác tải phụ lục hết thời gian; chưa đọc được đầy đủ định lý trong bản thảo đi kèm. Vì vậy không nói rằng bài hiện tại đã vượt công trình này hoặc có ưu tiên tuyệt đối. Không suy ra tình trạng bình duyệt của bản thảo chỉ từ một kho dữ liệu.

Phần có thể đề xuất để phân biệt là họ tương đương cụ thể gắn với reset, phân loại hướng sai lệch, và chế độ không nhận dạng trong catalog bốn lớp đúng. Muốn xác nhận ưu tiên của chính kết quả hẹp này, vẫn cần đối chiếu trực tiếp các định lý và lịch sử công bố liên quan. Tăng từ nghìn lên triệu lần chạy không thay được bước đó.

Các nguồn nền khác cho thấy burn-in gắn với an toàn, thiết kế phân biệt mô hình, virtual age và thay đổi thời lượng đều đã có. Burrell, Low Choy và Mengersen (MODSIM 2009) cũng phân biệt độ phù hợp toàn bộ với độ phù hợp ở đuôi phân phối. Do đó không được gọi nhận xét “fit tốt không bảo đảm dự báo rủi ro đúng” là phát hiện mới chung.

Nguồn đối chiếu:

<https://doi.org/10.17632/43whfyhkxd.1>

<https://doi.org/10.1016/j.ress.2024.109942>

<https://itl.nist.gov/div898/handbook/apr/section3/apr312.htm>

<https://mssanz.org.au/modsim09/A6/burrell.pdf>

## 5. Kết luận học thuật sau khi tăng dữ liệu

Đủ bằng chứng hơn để bảo vệ một nghiên cứu tính toán có điều kiện: giới hạn nhận dạng được chứng minh, khả năng sửa thiết kế được lượng hóa bằng dữ liệu lấy mẫu, và các thất bại khi giả định sai được công bố. Chưa đủ để bảo vệ một thuật toán vượt trội phổ quát, mức phổ biến công nghiệp, hoặc ưu tiên tuyệt đối so với công trình gần vừa tìm thấy.

Khuyến nghị giữ đóng góp ở phạm vi reset-specific identifiability và thiết kế quan sát. Bản mở rộng không được quảng bá thành “đã xác nhận tính mới tuyệt đối” hay “chắc được tạp chí rất chọn lọc chấp nhận”. Kết luận này được giữ ngay cả khi số lần chạy đã tăng mạnh.
