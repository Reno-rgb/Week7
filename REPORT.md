# Week 7 · Phân loại hoa Iris và so sánh các phương pháp AI

GitHub: [Reno-rgb/Week7](https://github.com/Reno-rgb/Week7)

Tài liệu UET.AI2010 ghi “Buổi 8” trong README và trang đầu PDF. Tên bài nộp giữ theo Week 7 của gói được giao.

## 1. Mục tiêu

Phân biệt hệ chuyên gia, học máy và học sâu (LLO15), giải thích kiến trúc mạng nơ-ron (LLO16) và so sánh k-NN với MLP trên cùng tập kiểm tra Iris theo trang 83.

## 2. Chạy lại

Từ thư mục gốc, dùng Python 3.13 và chạy lần lượt các lệnh sau.

```sh
python -m pip install -r requirements.txt
python code/04_knn_scratch.py
python code/15_iris.py
```

Các tệp 01–14 chạy độc lập theo cách tương tự. Đã có sẵn ba CSV. Chạy `python gen_data.py` sẽ ghi lại cả ba tệp, kể cả Iris lấy từ scikit-learn.

## 3. Thực nghiệm Iris

Mỗi hàng là một bông hoa. Dùng chiều dài và chiều rộng của đài và cánh hoa để dự đoán một trong ba loài. Loại cả mã nhãn và tên loài khỏi đầu vào vì tên loài đã cho biết đáp án.

- Dùng `train_test_split` với `random_state=42` và `stratify=y` để chia 150 mẫu thành 105 mẫu học và 45 mẫu kiểm tra. Mỗi loài có 35 mẫu học và 15 mẫu kiểm tra.
- Tệp 04 tính khoảng cách Euclid trên số đo gốc, chọn 5 điểm gần nhất và đếm phiếu bằng `np.bincount`. Tệp 15 dùng scikit-learn và chuẩn hóa cả k-NN lẫn MLP để so sánh cùng điều kiện. Chuẩn hóa thay đổi mức đóng góp của từng đặc trưng vào khoảng cách.
- Trong `make_pipeline`, StandardScaler học trung bình và độ lệch chuẩn từ tập huấn luyện. Khi dự đoán, nó dùng lại các giá trị này. Cây quyết định sâu tối đa 3 được thêm làm mốc so sánh.
- Theo trang 79, chạy thêm kiểm tra chéo 5 phần trên toàn bộ 150 mẫu. Mỗi lượt học trên 120 mẫu và đánh giá trên 30 mẫu còn lại. Pipeline học lại phép chuẩn hóa trong từng lượt để tránh dùng trước thông tin từ phần đánh giá.

### Mạng MLP hoạt động thế nào?

Mạng có 4 đầu vào, hai lớp ẩn lần lượt có 16 và 8 nơ-ron, rồi 3 đầu ra tương ứng với ba loài. Mỗi nơ-ron ẩn nhân đầu vào với trọng số, cộng lại cùng độ lệch rồi dùng ReLU để đưa giá trị âm về 0. Lớp cuối dùng softmax để tính xác suất cho từng loài. Mạng chọn loài có xác suất lớn nhất.

Khi học, mạng truyền dữ liệu từ đầu vào đến đầu ra, tính mất mát so với nhãn thật rồi lan truyền ngược để tìm mức ảnh hưởng của từng trọng số đến mất mát. Bộ tối ưu Adam cập nhật trọng số và độ lệch. Đặt `max_iter=2000` và `random_state=0` như trang 62.

## 4. Kết quả thực tế

Chạy bằng Python 3.13.16 với các phiên bản trong `requirements.txt`. Accuracy là số dự đoán đúng chia cho số mẫu kiểm tra. Cột cuối ghi trung bình ± độ lệch chuẩn qua 5 lượt.

| Mô hình | Đúng | Accuracy | Kiểm tra chéo |
|---|---:|---:|---:|
| k-NN tự viết, số đo gốc (04) | 44/45 | 97,78% | Chưa đo |
| k-NN chuẩn hóa (15) | 41/45 | 91,11% | 96,0% ± 2,5 điểm % |
| MLP chuẩn hóa (15) | 43/45 | 95,56% | 96,7% ± 3,0 điểm % |
| Cây quyết định (05, 15) | 42/45 | 93,33% | 96,0% ± 2,5 điểm % |

### Phân tích lỗi

Ma trận nhầm lẫn của hai mô hình chuẩn hóa có hàng là loài thật và cột là loài dự đoán. S, V và G lần lượt chỉ setosa, versicolor và virginica.

```text
k-NN   S   V   G       MLP    S   V   G
S     15   0   0       S     15   0   0
V      0  15   0       V      0  15   0
G      0   4  11       G      0   2  13
```

MLP nhận ra 13/15 hoa virginica (recall 86,7%). Hai hoa còn lại bị gán sang versicolor, nên trong 17 dự đoán versicolor chỉ 15 dự đoán đúng (precision 88,2%). k-NN chuẩn hóa mắc cùng loại lỗi với 4 hoa. Mỗi mẫu trong tập kiểm tra làm accuracy thay đổi khoảng 2,22 điểm phần trăm.

### Kiểm tra mã mẫu và dữ liệu

Đã chạy đủ 14 tệp mẫu và tệp 15. Ba CSV không có giá trị thiếu. Khi chạy `gen_data.py` trong thư mục riêng, cả ba bảng trùng bản gốc theo từng cột và từng dòng.

| Tệp | Cách làm và kết quả |
|---|---|
| 01–03 | Trên 60 dòng điểm thi, hồi quy theo giờ học và số buổi vắng đạt RMSE 0,71 và R² 0,897. Học 6 giờ, vắng 1 buổi cho dự đoán 6,6 điểm. Hạ gradient chỉ dùng giờ học giảm MSE từ 30,053 xuống 0,652 ở vòng 1500. Logistic phân loại đậu đạt 0,867. |
| 04–05 | Kết quả Iris ở bảng trên. Cây tách nhánh đầu tiên theo độ rộng cánh hoa với ngưỡng 0,70. |
| 06 | k-means gán 150 khách hàng vào tâm gần nhất rồi tính lại trung bình. Sau 8 vòng, ba cụm có 50, 60 và 40 người. |
| 07 | Sau 2000 lượt Q-learning, đi theo chính sách từ góc trên trái sẽ xuống 3 bước rồi sang phải 3 bước đến đích, tránh ô bẫy. |
| 08–10 | Perceptron đúng 100% với AND và OR, 50% với XOR. Tệp 09 tính xác suất 0,542, mất mát 0,210 rồi tính đạo hàm. MLP có lớp ẩn học XOR, giảm mất mát từ 0,2749 xuống 0,0006 và đúng cả 4 mẫu ở ngưỡng 0,5. |
| 11 | Trên moons, accuracy kiểm tra của logistic, k-NN, cây và MLP lần lượt là 0,908, 0,950, 0,908 và 0,942. |
| 12–13 | MLP nhận dạng chữ số đạt 1,000 trên tập học và 0,976 trên tập kiểm tra. Bộ lọc Sobel 3×3 biến ảnh 8×8 thành bản đồ 6×6. |
| 14 | Trên moons có nhiễu, accuracy kiểm tra khi không điều chuẩn là 0,850, khi phạt trọng số là 0,858 và khi dừng sớm là 0,800. |

## 5. Thảo luận

**Ba phương pháp khác nhau thế nào?** Hệ chuyên gia suy luận từ luật NẾU–THÌ do con người cung cấp. Học máy tìm quy luật từ ví dụ. Chẳng hạn, cây ở tệp 05 tự tìm ngưỡng 0,70 từ dữ liệu. Học sâu là một nhánh của học máy dùng mạng nhiều lớp để học dần các đặc trưng. k-NN lưu các mẫu để tra cứu khi dự đoán, còn MLP học trọng số trong lúc huấn luyện.

**Khi nào nên dùng hệ chuyên gia?** Khi quy định rõ, ổn định, ít ví dụ và cần giải thích từng quyết định. Ví dụ, hệ thống xét đăng ký môn có thể kiểm tra sinh viên đã qua môn tiên quyết và lớp còn chỗ hay chưa. Khi quy định đổi, người quản lý sửa luật tương ứng. Nếu khó mô tả ranh giới bằng luật nhưng có nhiều ví dụ gán nhãn, có thể học từ dữ liệu.

**Vì sao học sâu thường cần nhiều dữ liệu và năng lực tính toán?** Mạng lớn có nhiều trọng số nên dễ ghi nhớ một tập mẫu nhỏ. Dữ liệu đa dạng giúp mạng học đặc điểm chung. Mỗi lượt học phải tính đầu ra và đạo hàm qua nhiều lớp trên nhiều mẫu, lặp lại nhiều lần và lưu các giá trị trung gian. Với ảnh, mạng có thể học từ cạnh đến hình dạng rồi đến vật thể.

**Chuẩn bị buổi sau (trang 84).** CPU xử lý tác vụ tổng quát và phù hợp với bài Iris nhỏ. GPU thực hiện song song nhiều phép tính ma trận. TPU là bộ xử lý chuyên dụng cho các phép toán tensor trong học máy.

## 6. Kết luận

Với cùng bước chuẩn hóa, MLP đúng nhiều hơn k-NN hai mẫu. Qua 5 lượt, chênh lệch trung bình chỉ khoảng 0,7 điểm phần trăm, nhỏ hơn độ lệch chuẩn của từng mô hình. Bản k-NN gốc đúng nhiều nhất trên lần chia cố định. Hai bản k-NN khác cả cách cài đặt lẫn tiền xử lý, nên chưa thể quy toàn bộ chênh lệch cho chuẩn hóa. Với Iris, k-NN là lựa chọn đơn giản đáng thử trước khi tăng độ phức tạp của mạng.
