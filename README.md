# 🐱🐶 Nhận Diện Mèo và Chó - CNN AI

Dự án sử dụng Deep Learning để phân loại ảnh mèo và ảnh chó sử dụng mô hình VGG16 với giao diện web Streamlit.

## 📋 Nội Dung

1. [Tổng Quan Dự Án](#tổng-quan-dự-án)
2. [Yêu Cầu Hệ Thống](#yêu-cầu-hệ-thống)
3. [Cài Đặt](#cài-đặt)
4. [Chuẩn Bị Dữ Liệu](#chuẩn-bị-dữ-liệu)
5. [Huấn Luyện Mô Hình](#huấn-luyện-mô-hình)
6. [Chạy Ứng Dụng Web](#chạy-ứng-dụng-web)
7. [Cấu Trúc Dự Án](#cấu-trúc-dự-án)
8. [Kết Quả](#kết-quả)

---

## 🎯 Tổng Quan Dự Án

Dự án này gồm 2 phần chính:

- **train.py**: Huấn luyện mô hình CNN từ dữ liệu train
- **app.py**: Ứng dụng web Streamlit để dự đoán (classify) ảnh mèo/chó

### Công Nghệ Sử Dụng
- **VGG16**: Mô hình pre-trained
- **TensorFlow/Keras**: Framework Deep Learning
- **Streamlit**: Framework xây dựng web app
- **OpenCV**: Xử lý ảnh
- **scikit-learn**: Tiền xử lý dữ liệu

---

## 💻 Yêu Cầu Hệ Thống

- Python 3.8 trở lên
- Anaconda hoặc Miniconda (khuyên dùng)
- GPU NVIDIA (tùy chọn, sẽ nhanh hơn cho training)
- Tối thiểu 8GB RAM
- Internet để tải pre-trained weights VGG16

---

## 🚀 Cài Đặt

### Bước 1: Tạo Environment
```bash
# Tạo conda environment mới
conda create -n cnn python=3.10

# Kích hoạt environment
conda activate cnn
```

### Bước 2: Cài Đặt Các Thư Viện
```bash
# Cài đặt tất cả dependencies
pip install tensorflow keras opencv-python scikit-learn pillow pandas streamlit

# Hoặc cài từng cái một:
pip install tensorflow==2.13.0
pip install opencv-python==4.8.0.74
pip install scikit-learn==1.3.1
pip install pillow==10.0.0
pip install pandas==2.0.3
pip install streamlit==1.26.0
```

### Bước 3: Kiểm Tra Cài Đặt
```bash
python -c "import tensorflow; print(tensorflow.__version__)"
```

---

## 📁 Chuẩn Bị Dữ Liệu

### Cấu Trúc Thư Mục Dữ Liệu

Tạo thư mục `data` với cấu trúc như sau:

```
data/
├── cat/
│   ├── cat1.jpg
│   ├── cat2.jpg
│   ├── ...
│   └── catN.jpg
└── dog/
    ├── dog1.jpg
    ├── dog2.jpg
    ├── ...
    └── dogN.jpg
```

### Hướng Dẫn Chuẩn Bị Dữ Liệu

1. **Tạo thư mục**
   ```bash
   mkdir data
   mkdir data/cat
   mkdir data/dog
   ```

2. **Thêm ảnh**
   - Bỏ ảnh các con mèo vào `data/cat/`
   - Bỏ ảnh các con chó vào `data/dog/`
   - Khuyên dùng ít nhất 200-500 ảnh cho mỗi class

3. **Định dạng ảnh hỗ trợ**: JPG, PNG, JPEG

4. **Kích thước ảnh**: Không giới hạn (sẽ được resize về 128x128)

---

## 🔧 Huấn Luyện Mô Hình

### Bước 1: Chuẩn Bị Dữ Liệu
Script sẽ tự động:
- Đọc tất cả ảnh từ thư mục `data/cat/` và `data/dog/`
- Resize về kích thước 128x128 pixel
- Lưu trữ vào file `pix.data` dưới dạng pickle

### Bước 2: Chạy Training
```bash
python train.py
```

### Bước 3: Giải Thích Quá Trình Training

Khi chạy `train.py`, những điều sau sẽ xảy ra:

1. **Xử lý ảnh** (Processing Images)
   - Đọc tất cả ảnh từ thư mục data/
   - Resize mỗi ảnh về 128x128 pixel
   - Lưu vào file pix.data

2. **Chia dữ liệu** (Train/Test Split)
   - 80% data để training
   - 20% data để validation

3. **Xây dựng mô hình** (Model Architecture)
   - Upload VGG16 pre-trained (từ ImageNet)
   - Thêm lớp Dense để phân loại 2 class (mèo/chó)
   - Sử dụng sigmoid activation cho binary classification

4. **Huấn luyện** (Training)
   - Thực hiện 50 epoch
   - Batch size: 32
   - Data Augmentation để tăng diversity
   - Lưu weights tốt nhất sau mỗi epoch

5. **Kết quả**
   - Model được lưu thành `vggmodel.h5`
   - Weights tốt nhất được lưu theo pattern: `weights-{epoch:02d}-{val_accuracy:.2f}.hdf5`

### Tham Số Training

```python
Epochs: 50                    # số lần lặp toàn bộ dataset
Batch Size: 32               # số ảnh xử lý cùng lúc
Test Size: 0.2 (20%)        # phần trăm data dùng để validation
Optimizer: Adam              # thuật toán tối ưu
Loss Function: Binary Crossentropy  # hàm mất mát
```

### Data Augmentation

Để tránh overfitting, dữ liệu được tăng cường với:
- Xoay ảnh (20 độ)
- Phóng to/thu nhỏ (10%)
- Dịch chuyển (10% chiều rộng/dọc)
- Lật ngang
- Điều chỉnh độ sáng (0.2x - 1.5x)

### ⏱️ Thời Gian Training

- **CPU**: 30-60 phút (phụ thuộc số lượng ảnh)
- **GPU**: 5-15 phút

---

## 🌐 Chạy Ứng Dụng Web

### Bước 1: Kiểm Tra File Mô Hình

Đảm bảo bạn có các file sau trong thư mục project:
- `vggmodel.h5` - Model architecture
- `weights-33-0.88.hdf5` - Weights của model (hoặc file weights khác)
- `app.py` - Ứng dụng web

### Bước 2: Cập Nhật Weights (Nếu Cần)

Mở `app.py` và thay đổi tên file weights nếu cần:

```python
# Tìm dòng:
model.load_weights("weights-33-0.88.hdf5")

# Thay thành file weights của bạn (có val_accuracy cao nhất)
model.load_weights("weights-33-0.91.hdf5")
```

### Bước 3: Chạy Web App

```bash
streamlit run app.py
```

Hoặc chỉ định port:
```bash
streamlit run app.py --server.port 8501
```

### Bước 4: Sử Dụng Ứng Dụng

1. Trình duyệt sẽ tự động mở tại `http://localhost:8501`
2. Kéo và thả (drag & drop) các ảnh mèo/chó lên giao diện
3. Click nút **🚀 Predict All**
4. Xem kết quả trong bảng:
   - **File Name**: Tên file ảnh
   - **Prediction**: CAT (Mèo) hoặc DOG (Chó)
   - **Confidence**: Độ tin cậy (%)

---

## 📊 Cấu Trúc Dự Án

```
NhanDienChoMeoCNN/
│
├── app.py                      # Ứng dụng web Streamlit
├── train.py                    # Script huấn luyện
├── README.md                   # File hướng dẫn này
│
├── data/                       # Thư mục dữ liệu (cần tạo)
│   ├── cat/                    # Ảnh mèo
│   └── dog/                    # Ảnh chó
│
├── vggmodel.h5                # Model VGG16 đã lưu
├── weights-33-0.88.hdf5       # Weights tốt (88% accuracy)
├── weights-33-0.91.hdf5       # Weights tối ưu (91% accuracy)
└── pix.data                    # Dữ liệu đã xử lý (tạo khi training)
```

---

## 📈 Kết Quả

### Model Performance

Mô hình sử dụng:
- **Architecture**: VGG16 + Custom Dense Layers
- **Input Size**: 128 x 128 x 3
- **Output**: Binary Classification (Cat/Dog)
- **Val Accuracy**: ~88-91%

### Weights Files Có Sẵn

```
weights-33-0.88.hdf5  → 88% accuracy (epoch 33)
weights-33-0.91.hdf5  → 91% accuracy (epoch 33)
```

Chọn weights với accuracy cao nhất để có kết quả tốt nhất.

---

## 🐛 Troubleshooting

### Problem 1: Lỗi "No module named 'tensorflow'"
**Giải pháp:**
```bash
pip install tensorflow --upgrade
```

### Problem 2: Model file not found (vggmodel.h5)
**Giải pháp:**
- Chạy `train.py` để tạo model
- Hoặc download file từ nơi lưu trữ

### Problem 3: Streamlit không start
**Giải pháp:**
```bash
pip install --upgrade streamlit
streamlit run app.py --logger.level=debug
```

### Problem 4: Predictions không chính xác
**Giải pháp:**
- Kiểm tra ảnh đầu vào (kích thước, format)
- Thử dùng weights files khác
- Kiểm tra dữ liệu training có chất lượng không

### Problem 5: Out of Memory
**Giải pháp:**
- Giảm batch size trong `train.py`: từ 32 xuống 16
- Giảm số epoch: từ 50 xuống 30
- Chạy trên GPU nếu có

---

## 🎓 Học Tập & Cải Tiến

### Cách cải tiến mô hình:

1. **Tăng số lượng dữ liệu training**
   - Càng nhiều ảnh → model càng tốt

2. **Thay đổi architecture**
   - Thử các model khác: ResNet, EfficientNet, MobileNet

3. **Tuning hyperparameters**
   - Thay đổi learning rate, epochs, batch size

4. **Data augmentation mạnh hơn**
   - Thêm nhiều biến đổi khác nhau

5. **Transfer learning từ model khác**
   - Sử dụng model pre-trained từ domain khác

---

## 📝 Notes

- Script sẽ in ra thông tin chi tiết khi training
- Kiểm tra độ chính xác (accuracy) trên tập validation
- Lưu lại weights tốt nhất cho production

---

## 🤝 Hỗ Trợ

Nếu gặp vấn đề:
1. Đọc lại phần Troubleshooting
2. Kiểm tra version các thư viện
3. Xem output chi tiết khi chạy script

---

**Last Updated**: 18/03/2026

Happy Training! 🚀🐱🐶
