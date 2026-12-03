from pathlib import Path
import json
import hashlib
import time
import html
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'ket_qua'
st.set_page_config(page_title='CoDaiLab • Nhóm 2', page_icon='🌱', layout='wide')
st.markdown('''<style>
.block-container{max-width:1380px;padding-top:2.6rem;padding-bottom:3rem}
h1{font-family:Georgia,serif!important;font-size:2.6rem!important;letter-spacing:-1px;color:#193d28!important}
h2,h3{color:#203c2a!important} [data-testid="stSidebar"]{border-right:1px solid #dfe6dd}
[data-testid="stSidebar"] .block-container{padding-top:2rem}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:18px!important}
[data-testid="stMetric"]{background:#fff;border:1px solid #e0e7df;border-radius:14px;padding:18px}
[data-testid="stFileUploader"]{border:1px dashed #a5bba9;border-radius:14px;padding:12px}
.stButton>button{border-radius:10px;min-height:43px}.stButton>button[kind="primary"]{background:#1f6f43;color:white}
[data-testid="stImage"] img{border-radius:12px}
.eyebrow{font-size:11px;font-weight:700;letter-spacing:2px;color:#6c7b6e;margin-bottom:6px}
.brand{font-size:27px;font-weight:750;color:#1f6f43}.badge{display:inline-block;background:#e4efe7;color:#236641;padding:6px 12px;border-radius:20px;font-size:12px;margin-bottom:12px}
.empty{padding:54px 20px;text-align:center;background:#f4f7f2;border:1px dashed #d1ddcd;border-radius:14px;color:#647568}
.result{font-family:Georgia,serif;font-size:32px;color:#1d5733;margin:8px 0}
.note{font-size:13px;color:#6a776c} .stDownloadButton>button{border-radius:10px}
</style>''', unsafe_allow_html=True)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def discover_data():
    paths = [p.parent for p in ROOT.glob('Dataset_CayCon_AnhRo/**/class_names.json')
             if all((p.parent / s).is_dir() for s in ['train', 'validation', 'test'])]
    return paths[0] if len(paths) == 1 else None


DATA = discover_data()
EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


@st.cache_data(ttl=60)
def inventory(folder):
    if not folder:
        return pd.DataFrame(), {}
    base = Path(folder)
    names = sorted(p.name for p in (base / 'train').iterdir() if p.is_dir())
    rows, files = [], {}
    for name in names:
        row = {'Loài': name}
        for split in ['train', 'validation', 'test']:
            items = sorted(p for p in (base / split / name).rglob('*') if p.is_file() and p.suffix.lower() in EXT)
            files[(split, name)] = [str(p) for p in items]
            row[split] = len(items)
        row['Tổng'] = sum(row[s] for s in ['train', 'validation', 'test'])
        rows.append(row)
    return pd.DataFrame(rows), files


@st.cache_resource
def load_model(version, label_version):
    import tensorflow as tf
    model = tf.keras.models.load_model(OUT / 'model.keras', compile=False)
    names = read_json(OUT / 'class_names.json')
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError('class_names.json phải là danh sách tên lớp theo thứ tự huấn luyện.')
    if model.output_shape[-1] != len(names):
        raise ValueError('Số lớp của mô hình không khớp danh sách nhãn.')
    return model, names


def prepare(im):
    import tensorflow as tf
    side = max(im.size)
    square = Image.new('RGB', (side, side), (0, 0, 0))
    square.paste(im, ((side-im.width)//2, (side-im.height)//2))
    arr = tf.image.resize(np.asarray(square, dtype=np.float32), [224, 224], method='bilinear')
    return tf.expand_dims(arr, 0), np.clip(arr.numpy(), 0, 255).astype('uint8')


def title(name, description):
    st.markdown('<div class="eyebrow">ĐỒ ÁN HỌC MÁY / NHÓM 2</div>', unsafe_allow_html=True)
    st.title(name)
    st.caption(description)
    st.write('')


def csv_download(df, name):
    st.download_button('Tải bảng CSV', df.to_csv(index=False).encode('utf-8-sig'), name, 'text/csv')


with st.sidebar:
    st.markdown('<div class="brand">🌱 CoDaiLab</div>', unsafe_allow_html=True)
    st.caption('NHẬN DẠNG LOÀI CÂY CON')
    st.write('')
    page = st.radio('Điều hướng', ['Nhận dạng ảnh', 'Bộ dữ liệu', 'Huấn luyện', 'Kết quả thực nghiệm', 'Hướng dẫn'], label_visibility='collapsed')
    st.divider()
    st.markdown('**Nhóm 2 · Học máy**')
    st.caption('Hà Đức Vinh · Nhóm trưởng\n\nVũ Mạnh · Thành viên\n\nNông Nhật Minh · Thành viên')
    st.divider()
    st.caption('Chạy trên máy cá nhân\n\nPython · TensorFlow · Streamlit')
    if st.button('Làm mới dữ liệu'):
        st.cache_data.clear()
        st.rerun()

frame, files = inventory(str(DATA) if DATA else '')
ready = all((OUT / f).exists() for f in ['model.keras', 'class_names.json'])

if page == 'Nhận dạng ảnh':
    title('Nhận dạng cây con.', 'Tải ảnh lên, xem dự đoán và đối chiếu ba loài có điểm cao nhất.')
    st.markdown('<span class="badge">MobileNetV2 · Học chuyển giao</span>', unsafe_allow_html=True)
    left, right = st.columns([1.05, 1], gap='large')
    im, raw, actual = None, None, None
    with left, st.container(border=True):
        st.subheader('Ảnh đầu vào')
        source = st.radio('Nguồn ảnh', ['Tải ảnh lên', 'Ảnh mẫu từ tập test'], horizontal=True)
        if source == 'Tải ảnh lên':
            upload = st.file_uploader('JPG, JPEG, PNG, WEBP · Một cây chính trong ảnh', type=['jpg', 'jpeg', 'png', 'webp'])
            if upload:
                raw = upload.getvalue()
        elif not frame.empty:
            actual = st.selectbox('Nhãn thật của ảnh mẫu', frame['Loài'].tolist())
            choices = files.get(('test', actual), [])
            if choices:
                choice = st.selectbox('Chọn ảnh kiểm thử', choices, format_func=lambda p: Path(p).name)
                raw = Path(choice).read_bytes()
            else:
                st.info('Lớp này không có ảnh kiểm thử.')
        else:
            st.info('Chưa tìm thấy dataset. Bạn vẫn có thể tải ảnh lên.')
        if raw:
            try:
                import io
                im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB')
                st.image(im, width='stretch')
                st.caption(f'Ảnh gốc: {im.width} × {im.height} pixel')
            except (OSError, ValueError, Image.DecompressionBombError):
                st.error('Không đọc được ảnh. Hãy chọn tệp JPG hoặc PNG hợp lệ.')
        else:
            st.markdown('<div class="empty">🌿<br><br>Chọn một ảnh cây con để bắt đầu<br><small>Ảnh rõ nét · Một cây chính · Ánh sáng phù hợp</small></div>', unsafe_allow_html=True)
        st.caption('Mô hình: ket_qua/model.keras')
        if not ready:
            st.warning('Thiếu model.keras hoặc class_names.json trong thư mục ket_qua.')
        run = st.button('Phân loại ảnh →', type='primary', width='stretch', disabled=im is None or not ready)
        if im is not None and st.checkbox('Xem ảnh sau tiền xử lý 224 × 224'):
            _, preview = prepare(im)
            st.image(preview, width=224)
    with right, st.container(border=True):
        st.subheader('Kết quả nhận dạng')
        key = hashlib.sha256(raw).hexdigest() if raw and im is not None else None
        version = (OUT / 'model.keras').stat().st_mtime_ns if ready else 0
        label_version = (OUT / 'class_names.json').stat().st_mtime_ns if ready else 0
        result_key = (key, version, label_version)
        if run:
            try:
                with st.spinner('Đang nạp mô hình và nhận dạng...'):
                    model, names = load_model(version, label_version)
                    batch, _ = prepare(im)
                    start = time.perf_counter()
                    scores = model(batch, training=False).numpy()[0]
                    elapsed = time.perf_counter()-start
                    if not np.all(np.isfinite(scores)):
                        raise ValueError('Mô hình trả về giá trị không hợp lệ.')
                    st.session_state['prediction'] = (result_key, names, scores.tolist(), elapsed)
            except Exception as exc:
                st.error(f'Không thể nhận dạng: {exc}')
        result = st.session_state.get('prediction')
        if result and key and result[0] == result_key:
            _, names, values, elapsed = result
            scores = np.array(values)
            order = np.argsort(scores)[::-1]
            predicted = names[int(order[0])]
            st.caption('LOÀI CÓ ĐIỂM CAO NHẤT')
            st.markdown(f'<div class="result">{html.escape(predicted)}</div>', unsafe_allow_html=True)
            st.metric('Điểm softmax', f'{scores[order[0]]:.2%}')
            st.write('**Ba kết quả đứng đầu**')
            for idx in order[:3]:
                st.write(f'{names[idx]} — {scores[idx]:.2%}')
                st.progress(float(np.clip(scores[idx], 0, 1)))
            st.caption(f'Thời gian suy luận: {elapsed*1000:.0f} ms · Không tính thời gian nạp mô hình')
            if actual:
                st.info(f'Nhãn thật: {actual} · ' + ('Dự đoán đúng' if actual == predicted else 'Dự đoán sai'))
            pred_df = pd.DataFrame({'Loài': [names[i] for i in order], 'Điểm softmax': scores[order]})
            csv_download(pred_df, 'du_doan.csv')
        else:
            st.markdown('<div class="empty">Kết quả sẽ xuất hiện tại đây<br><br><small>Chọn ảnh rồi bấm Phân loại ảnh</small></div>', unsafe_allow_html=True)
        st.divider()
        st.caption('Điểm softmax không phải xác suất bảo đảm đúng. Mô hình luôn chọn trong các lớp đã học, kể cả với ảnh ngoài phạm vi.')

elif page == 'Bộ dữ liệu':
    title('Bộ dữ liệu.', 'Thống kê trực tiếp các ảnh đang có trong train, validation và test.')
    if frame.empty:
        st.warning('Đặt thư mục Dataset_CayCon_AnhRo cạnh app.py. Bên trong cần có train, validation, test và class_names.json.')
        st.stop()
    for col, name, value in zip(st.columns(4), ['Tổng ảnh', 'Huấn luyện', 'Kiểm định', 'Kiểm thử'], [frame['Tổng'].sum(), frame.train.sum(), frame.validation.sum(), frame.test.sum()]):
        col.metric(name, int(value))
    st.subheader('Phân bố ảnh theo loài')
    st.bar_chart(frame.set_index('Loài')[['train', 'validation', 'test']], color=['#1f6f43', '#87af8c', '#c9d7b4'])
    with st.container(border=True):
        st.subheader('Bảng thống kê các lớp')
        st.dataframe(frame, hide_index=True, width='stretch')
        csv_download(frame, 'thong_ke_dataset.csv')
    a,b = st.columns(2)
    with a:
        split = st.selectbox('Tập dữ liệu', ['train', 'validation', 'test'])
    with b:
        species = st.selectbox('Loài', frame['Loài'])
    samples = files.get((split, species), [])
    page_num = st.number_input('Trang ảnh (6 ảnh/trang)', min_value=1, max_value=max(1,(len(samples)+5)//6), value=1)
    for col, p in zip(st.columns(3)*2, samples[(page_num-1)*6:page_num*6]):
        with col:
            st.image(p, caption=Path(p).name, width='stretch')
    st.caption('Nguồn: Plant Seedlings V2. Bộ ảnh đã lọc của dự án; số lượng giữa các lớp không cân bằng. Chưa xác minh hoàn toàn tính độc lập theo cá thể cây giữa các tập.')

elif page == 'Huấn luyện':
    title('Huấn luyện mô hình.', 'Theo dõi lần huấn luyện đã lưu trên máy của nhóm.')
    a,b = st.columns([1,2])
    with a, st.container(border=True):
        st.subheader('Phương pháp đã triển khai')
        st.write('**MobileNetV2 + bộ phân loại**')
        st.write('Trọng số khởi tạo ImageNet; đóng băng mạng nền; huấn luyện lớp phân loại.')
        st.write('Ảnh RGB → 224 × 224 → tăng cường dữ liệu → chuẩn hóa trong mô hình → mạng nền → pooling → dropout → softmax.')
        st.caption('Mô tả tương ứng train.py đã dùng trong hướng dẫn. Khi sửa train.py, cần cập nhật mô tả cấu hình.')
        st.info('Trang này hiển thị lịch sử đã lưu, không tự khởi chạy huấn luyện lại.')
    with b, st.container(border=True):
        path = OUT / 'lich_su_huan_luyen.csv'
        if path.exists():
            history = pd.read_csv(path)
            history.index = np.arange(1, len(history)+1)
            history.index.name = 'Epoch'
            st.subheader('Đường cong học')
            st.caption(f'Số epoch đã chạy: {len(history)}')
            for columns in [['accuracy', 'val_accuracy'], ['loss', 'val_loss']]:
                if all(c in history for c in columns):
                    st.line_chart(history[columns], color=['#1f6f43','#d59c45'])
            if 'val_loss' in history:
                st.caption(f'Epoch có val_loss thấp nhất: {history.val_loss.idxmin()}. Checkpoint được chọn theo val_loss, không theo test.')
            with st.expander('Xem lịch sử từng epoch'):
                st.dataframe(history, width='stretch')
                csv_download(history.reset_index(), 'lich_su_huan_luyen.csv')
        else:
            st.info('Chưa có lich_su_huan_luyen.csv.')
    st.caption('Chưa có kết quả các thí nghiệm E02/E03; không hiển thị số liệu so sánh giả lập.')

elif page == 'Kết quả thực nghiệm':
    title('Kết quả thực nghiệm.', 'Các chỉ số và biểu đồ được đọc từ thư mục ket_qua.')
    path = OUT / 'metrics.json'
    if path.exists():
        metrics = read_json(path)
        a,b,c = st.columns(3)
        a.metric('Test Accuracy', f"{metrics['accuracy']:.2%}")
        b.metric('Test Macro F1', f"{metrics['macro_f1']:.4f}")
        c.metric('Số ảnh kiểm thử', metrics.get('test_images','—'))
        st.download_button('Tải chỉ số JSON', path.read_bytes(), 'metrics.json', 'application/json')
    else:
        st.info('Chưa tìm thấy metrics.json.')
    left,right = st.columns([1.3,1])
    with left, st.container(border=True):
        st.subheader('Ma trận nhầm lẫn')
        path = OUT / 'ma_tran_nham_lan.png'
        if path.exists():
            st.image(str(path), width='stretch')
            st.download_button('Tải ảnh ma trận', path.read_bytes(), path.name, 'image/png')
        else:
            st.info('Chưa có ảnh ma trận nhầm lẫn.')
    with right, st.container(border=True):
        st.subheader('Đánh giá từng loài')
        path = OUT / 'danh_gia_tung_loai.csv'
        if path.exists():
            report = pd.read_csv(path, index_col=0)
            st.dataframe(report, width='stretch')
            csv_download(report.reset_index(), 'danh_gia_tung_loai.csv')
            if 'f1-score' in report and 'support' in report:
                per_class = report.drop(index=['accuracy','macro avg','weighted avg','micro avg'], errors='ignore')
                low = per_class.sort_values('f1-score').head(3)
                st.write('**Các lớp cần xem xét thêm theo F1**')
                st.dataframe(low[['f1-score','support']], width='stretch')
        else:
            st.info('Chưa có báo cáo từng loài.')
    st.warning('Kết quả chỉ phản ánh tập kiểm thử hiện tại. Một số lớp có ít ảnh; chưa xác minh hoàn toàn việc tách theo cá thể cây và chưa đánh giá ngoài đồng ruộng.')

else:
    title('Hướng dẫn & phương pháp.', 'Chuẩn bị phần trình diễn và giải thích kết quả của nhóm.')
    with st.container(border=True):
        st.subheader('Trình diễn trong buổi báo cáo')
        st.markdown('1. Mở **Bộ dữ liệu**: giải thích số ảnh, các lớp và ba tập dữ liệu.\n2. Mở **Huấn luyện**: nêu MobileNetV2, học chuyển giao và cách chọn checkpoint.\n3. Mở **Nhận dạng ảnh**: tải ảnh hoặc chọn mẫu test, bấm Phân loại ảnh.\n4. Đối chiếu nhãn thật; trình bày cả trường hợp đúng và sai.\n5. Mở **Kết quả thực nghiệm**: giải thích Accuracy, Macro F1 và ma trận nhầm lẫn.')
    for name, content in [
        ('Vì sao chọn MobileNetV2?', 'Mạng nền tương đối gọn; dùng các đặc trưng đã học từ ImageNet và huấn luyện bộ phân loại cho các loài cây con.'),
        ('Accuracy và Macro F1 khác nhau thế nào?', 'Accuracy là tỉ lệ ảnh dự đoán đúng trên toàn tập. Macro F1 là trung bình F1 của các lớp, cho mỗi lớp trọng số ngang nhau; hữu ích khi số ảnh giữa các lớp không cân bằng.'),
        ('Tiền xử lý ảnh trên web', 'Sửa hướng EXIF, chuyển RGB, đệm đen thành ảnh vuông, resize bilinear 224 × 224. Giữ giá trị 0–255 vì mô hình đã có lớp Rescaling. Không chuẩn hóa lần thứ hai.'),
        ('Phạm vi và giới hạn', 'Phân loại một cây chính trong ảnh, chưa phát hiện nhiều cây hoặc khoanh vùng cỏ dại. Vai trò cây trồng/cỏ dại phụ thuộc bối cảnh canh tác. Ảnh lạ vẫn có thể bị gán vào một trong các lớp đã học.'),
        ('Dữ liệu và quyền sử dụng', 'Nguồn Plant Seedlings Dataset / Plant Seedlings V2. Khi chia sẻ dữ liệu cần giữ thông tin tác giả và giấy phép trong README của dataset. Bản lọc ảnh không phải một nguồn dữ liệu độc lập mới.'),
    ]:
        with st.expander(name):
            st.write(content)
    st.link_button('Nguồn Plant Seedlings Dataset', 'https://vision.eng.au.dk/plant-seedlings-dataset/')
    st.caption('Nhóm: Hà Đức Vinh · Vũ Mạnh · Nông Nhật Minh')

st.divider()
st.caption('CoDaiLab · Nhận dạng loài cây con phục vụ kiểm soát cỏ dại giai đoạn sớm · Nhóm 2')
