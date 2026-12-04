# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt`; các vòng dùng cùng cấu hình 50 epoch, ảnh 640 px, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh; car 75, truck 9, pedestrian 7 (tổng 91 box).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: dùng `tools/al.py init --seed 42`; công cụ phân bố lựa chọn giữa các đoạn ghi để tập ban đầu đa dạng.
- **Quy ước tôi tự thêm khi gán nhãn**: N/A — không ghi nhận quy ước bổ sung ngoài [hướng dẫn gán nhãn](docs/GUIDELINE.md).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.567 | 0.694 | 0.747 | 0.720 | 0.773 | 0.069 | 0.857 |
| round0 | 20 | 0.525 | 0.766 | 0.791 | 0.778 | 0.826 | 0.064 | 0.686 |
| round1 | 35 | 0.566 | 0.738 | 0.835 | 0.784 | 0.870 | 0.081 | 0.748 |
| round2 | 50 | 0.580 | 0.724 | 0.835 | 0.776 | 0.856 | 0.117 | 0.769 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 54 / 3 / 1 / 7 / 5 | `d19_093.jpg` (uncertainty 0.9569, 11 predicted boxes): highest score in the round; the score indicates borderline/uncertain box confidences. |
| round2 | 15 / 15 | 47 / 1 / 0 / 3 / 2 | `d19_271.jpg` (uncertainty 0.9066, 5 predicted boxes): highest score in the round; the score indicates borderline/uncertain box confidences. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): mAP50 tăng từ 0.567 ở baseline lên 0.580 ở round2. AP50 car tăng 0.773 → 0.856; truck 0.069 → 0.117; pedestrian giảm 0.857 → 0.769. Round0 giảm mAP50 xuống 0.525 trước khi round1 và round2 tăng trở lại.
- Lớp car cải thiện nhiều nhất so với baseline (+0.083 AP50). Truck cải thiện +0.048 nhưng vẫn là lớp yếu nhất (AP50 0.117), phù hợp với số lượng nhãn test ít (9 box). Pedestrian giảm 0.088 AP50 so với baseline; với chỉ 7 box test, kết quả có thể dao động đáng kể.
- **Lỗi theo ID ảnh**: ở `d19_070.jpg`, nhãn test là truck cho xe dịch vụ bị cắt ở mép trái, nhưng model dự đoán car (confidence 0.878) với box chồng khít vùng vật thể (IoU xấp xỉ 0.88). Đây vừa là một truck bị bỏ sót vừa là một car nhận nhầm; giả thuyết là model còn nhầm ranh giới car/truck, nhất là với pickup/xe dịch vụ.
- 20 ảnh round0 do seed 42 phân bố giữa các đoạn ghi. Các ảnh round1 và round2 được chọn theo uncertainty của model, mỗi vòng 15 ảnh và không lặp lại ảnh đã chọn trước. Ví dụ ảnh có điểm uncertainty cao nhất lần lượt là `d19_093.jpg` (0.9569) và `d19_271.jpg` (0.9066).

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi và phân bố lớp mất cân bằng (75 car, 9 truck, 7 pedestrian) giới hạn khả năng khái quát hóa; AP50, đặc biệt ở truck và pedestrian, nhạy với một vài dự đoán. Các kết quả chỉ nên so sánh trên cùng bộ test này, không đại diện cho mọi điều kiện giao thông.
- Tôi dừng ở round2 sau hai vòng active learning bắt buộc. Nếu có thêm hai giờ, tôi sẽ rà soát các lỗi car/truck và chất lượng nhãn liên quan, sau đó cân nhắc chạy vòng 3 trên các ảnh model đã chọn và so sánh lại trên cùng bộ test.
