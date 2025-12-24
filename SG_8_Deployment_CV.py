import streamlit as st
from ultralytics import YOLO
from PIL import Image
import time

MODEL_PATH = "classification.pt"

DISEASE_INFO = {
    "Apple___Apple_scab": {
        "explanation": "Apple scab adalah penyakit jamur yang menyebabkan bercak hitam pada daun dan buah apel. Penyakit ini dapat mengurangi kualitas buah secara signifikan.",
        "treatment": "Buang daun yang terinfeksi, aplikasikan fungisida berbasis tembaga di awal musim, dan pastikan sirkulasi udara yang baik di sekitar pohon."
    },
    "Apple___Black_rot": {
        "explanation": "Black rot menyebabkan pembusukan buah dan kanker pada cabang pohon apel. Infeksi dimulai dengan bercak ungu yang kemudian menjadi hitam.",
        "treatment": "Potong dan buang bagian yang terinfeksi, aplikasikan fungisida saat musim semi, dan jaga kebersihan area di bawah pohon dari dedaunan yang jatuh."
    },
    "Apple___Cedar_apple_rust": {
        "explanation": "Cedar apple rust adalah penyakit jamur yang membutuhkan dua inang berbeda untuk menyelesaikan siklus hidupnya. Menyebabkan bercak oranye pada daun apel.",
        "treatment": "Aplikasikan fungisida protektif di awal musim, jauhkan pohon cedar dari area penanaman apel, dan buang gall dari pohon cedar terdekat."
    },
    "Apple___healthy": {
        "explanation": "Tanaman apel dalam kondisi sehat tanpa tanda-tanda penyakit. Daun berwarna hijau normal dan tidak ada bercak atau kerusakan.",
        "treatment": "Lanjutkan perawatan rutin dengan penyiraman teratur, pemupukan seimbang, dan monitoring berkala untuk deteksi dini penyakit."
    },
    "Blueberry___healthy": {
        "explanation": "Tanaman blueberry dalam kondisi sehat dengan daun hijau dan pertumbuhan normal. Tidak ada tanda-tanda infeksi atau defisiensi nutrisi.",
        "treatment": "Pertahankan pH tanah antara 4.5-5.5, berikan mulsa organik, dan pastikan drainase yang baik untuk mencegah penyakit akar."
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "explanation": "Powdery mildew menyebabkan lapisan putih seperti tepung pada daun cherry. Penyakit ini dapat mengurangi fotosintesis dan kualitas buah.",
        "treatment": "Aplikasikan fungisida sulfur atau neem oil, tingkatkan sirkulasi udara dengan pemangkasan, dan hindari penyiraman dari atas."
    },
    "Cherry_(including_sour)___healthy": {
        "explanation": "Tanaman cherry dalam kondisi sehat dengan daun hijau mengkilap dan pertumbuhan vigor. Tidak ada tanda-tanda stress atau penyakit.",
        "treatment": "Lakukan pemangkasan rutin untuk bentuk pohon, berikan pupuk seimbang di musim semi, dan monitor untuk hama seperti aphids."
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "explanation": "Gray leaf spot menyebabkan bercak persegi panjang abu-abu pada daun jagung. Dapat mengurangi hasil panen hingga 50% jika tidak ditangani.",
        "treatment": "Rotasi tanaman dengan non-grass crops, gunakan varietas resisten, dan aplikasikan fungisida jika infeksi parah."
    },
    "Corn_(maize)___Common_rust_": {
        "explanation": "Common rust ditandai dengan pustula coklat kemerahan pada kedua sisi daun jagung. Lebih umum terjadi dalam kondisi lembab dan sejuk.",
        "treatment": "Tanam varietas resisten, aplikasikan fungisida jika diperlukan, dan pastikan jarak tanam yang cukup untuk sirkulasi udara."
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "explanation": "Northern Leaf Blight menyebabkan lesi panjang berbentuk cerutu pada daun jagung. Penyakit ini berkembang cepat dalam kondisi hangat dan lembab.",
        "treatment": "Gunakan benih resisten, praktikkan rotasi tanaman minimal 2 tahun, dan aplikasikan fungisida pada tahap awal infeksi."
    },
    "Corn_(maize)___healthy": {
        "explanation": "Tanaman jagung sehat dengan daun hijau tua dan batang kuat. Pertumbuhan normal tanpa tanda-tanda penyakit atau defisiensi nutrisi.",
        "treatment": "Berikan nitrogen yang cukup selama pertumbuhan vegetatif, pastikan irigasi teratur, dan kontrol gulma untuk mengurangi kompetisi."
    },
    "Grape___Black_rot": {
        "explanation": "Black rot adalah penyakit serius pada anggur yang menyebabkan buah membusuk dan menjadi mumi hitam. Daun juga menunjukkan bercak coklat dengan tepi gelap.",
        "treatment": "Buang buah dan daun yang terinfeksi, aplikasikan fungisida secara preventif, dan pastikan kanopi terbuka untuk sirkulasi udara."
    },
    "Grape___Esca_(Black_Measles)": {
        "explanation": "Esca atau Black Measles menyebabkan garis-garis pada daun dan buah anggur yang tampak seperti bercak campak. Penyakit ini dapat membunuh tanaman secara perlahan.",
        "treatment": "Potong kayu mati, hindari luka pada batang, dan tidak ada fungisida yang efektif - fokus pada pencegahan dan sanitasi."
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "explanation": "Isariopsis Leaf Spot menyebabkan bercak coklat angular pada daun anggur. Infeksi berat dapat menyebabkan defoliasi prematur.",
        "treatment": "Aplikasikan fungisida tembaga, buang daun yang jatuh untuk mengurangi inokulum, dan tingkatkan drainase udara dalam kanopi."
    },
    "Grape___healthy": {
        "explanation": "Tanaman anggur sehat dengan daun hijau dan pertumbuhan sulur yang baik. Buah berkembang normal tanpa tanda-tanda penyakit.",
        "treatment": "Lakukan pemangkasan musim dingin untuk bentuk, berikan mulsa organik, dan monitor untuk powdery mildew secara teratur."
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "explanation": "Huanglongbing atau citrus greening adalah penyakit bakterial mematikan yang disebarkan oleh serangga psyllid. Menyebabkan buah kecil, pahit, dan tanaman mati perlahan.",
        "treatment": "Kontrol serangga vektor dengan insektisida, buang pohon yang terinfeksi untuk mencegah penyebaran, dan gunakan bibit bersertifikat bebas penyakit."
    },
    "Peach___Bacterial_spot": {
        "explanation": "Bacterial spot menyebabkan bercak hitam pada daun dan buah persik. Daun yang terinfeksi berat akan gugur prematur.",
        "treatment": "Aplikasikan tembaga bactericide di musim gugur dan awal musim semi, pilih varietas resisten, dan hindari overhead irrigation."
    },
    "Peach___healthy": {
        "explanation": "Tanaman persik sehat dengan daun hijau panjang dan pertumbuhan vigor. Bunga dan buah berkembang normal.",
        "treatment": "Lakukan penjarangan buah untuk ukuran lebih baik, berikan pupuk seimbang, dan lakukan pemangkasan untuk bentuk terbuka."
    },
    "Pepper,_bell___Bacterial_spot": {
        "explanation": "Bacterial spot pada paprika menyebabkan bercak coklat dengan halo kuning pada daun. Dapat menginfeksi buah dan mengurangi nilai jual.",
        "treatment": "Gunakan benih bebas penyakit, rotasi dengan tanaman non-solanaceous, dan aplikasikan bactericide berbasis tembaga."
    },
    "Pepper,_bell___healthy": {
        "explanation": "Tanaman paprika sehat dengan daun hijau gelap dan buah berkembang baik. Tidak ada tanda-tanda penyakit atau stress nutrisi.",
        "treatment": "Berikan kalsium yang cukup untuk mencegah blossom end rot, pastikan penyiraman konsisten, dan mulsa untuk menjaga kelembaban."
    },
    "Potato___Early_blight": {
        "explanation": "Early blight menyebabkan bercak konsentris seperti target pada daun kentang bagian bawah. Penyakit ini berkembang dalam kondisi hangat dan lembab.",
        "treatment": "Rotasi tanaman minimal 3 tahun, aplikasikan fungisida preventif, dan buang daun bagian bawah yang terinfeksi."
    },
    "Potato___Late_blight": {
        "explanation": "Late blight adalah penyakit paling destruktif pada kentang yang dapat merusak seluruh tanaman dalam hitungan hari. Menyebabkan bercak coklat basah pada daun dan umbi.",
        "treatment": "Aplikasikan fungisida secara preventif dalam cuaca lembab, hancurkan tanaman terinfeksi, dan gunakan benih bersertifikat."
    },
    "Potato___healthy": {
        "explanation": "Tanaman kentang sehat dengan dedaunan hijau penuh dan pertumbuhan umbi yang baik. Tidak ada tanda-tanda penyakit jamur atau bakteri.",
        "treatment": "Berikan nitrogen yang cukup tetapi tidak berlebihan, praktikkan hilling untuk melindungi umbi, dan pastikan drainase baik."
    },
    "Raspberry___healthy": {
        "explanation": "Tanaman raspberry sehat dengan canes kuat dan daun hijau. Buah berkembang normal dengan ukuran dan warna yang baik.",
        "treatment": "Buang canes tua setelah panen, berikan mulsa organik, dan pastikan support yang baik untuk pertumbuhan vertikal."
    },
    "Soybean___healthy": {
        "explanation": "Tanaman kedelai sehat dengan daun trifoliate hijau dan polong berkembang baik. Nodulasi akar normal untuk fiksasi nitrogen.",
        "treatment": "Inokulasi benih dengan rhizobia yang tepat, kontrol gulma di awal musim, dan monitor untuk insect pests seperti aphids."
    },
    "Squash___Powdery_mildew": {
        "explanation": "Powdery mildew pada labu menyebabkan lapisan putih pada daun dan dapat mengurangi fotosintesis. Umum terjadi pada akhir musim.",
        "treatment": "Aplikasikan fungisida sulfur atau baking soda spray, tingkatkan sirkulasi udara, dan tanam varietas resisten jika tersedia."
    },
    "Strawberry___Leaf_scorch": {
        "explanation": "Leaf scorch menyebabkan bercak ungu yang kemudian menjadi coklat pada daun strawberry. Dapat mengurangi vigor tanaman dan hasil buah.",
        "treatment": "Buang daun yang terinfeksi, aplikasikan fungisida di musim semi dan gugur, dan pastikan drainase yang baik."
    },
    "Strawberry___healthy": {
        "explanation": "Tanaman strawberry sehat dengan daun hijau cerah dan runner berkembang baik. Bunga dan buah terbentuk normal.",
        "treatment": "Renovasi tanaman setelah panen dengan memotong daun tua, berikan pupuk seimbang, dan ganti mulsa secara berkala."
    },
    "Tomato___Bacterial_spot": {
        "explanation": "Bacterial spot pada tomat menyebabkan bercak hitam kecil pada daun dan buah. Penyakit berkembang cepat dalam kondisi hangat dan lembab.",
        "treatment": "Gunakan transplant sehat, hindari overhead watering, dan aplikasikan bactericide berbasis tembaga sebagai preventif."
    },
    "Tomato___Early_blight": {
        "explanation": "Early blight menyebabkan bercak coklat konsentris pada daun bawah tomat. Dapat menyebar ke atas dan menginfeksi buah.",
        "treatment": "Mulsa untuk mencegah splash tanah, buang daun bawah yang terinfeksi, dan aplikasikan fungisida secara teratur."
    },
    "Tomato___Late_blight": {
        "explanation": "Late blight pada tomat menyebabkan bercak coklat kehijauan yang cepat membesar pada daun dan batang. Dapat menghancurkan tanaman dalam waktu singkat.",
        "treatment": "Aplikasikan fungisida preventif dalam cuaca lembab, buang tanaman terinfeksi segera, dan tingkatkan sirkulasi udara."
    },
    "Tomato___Leaf_Mold": {
        "explanation": "Leaf mold menyebabkan bercak kuning di atas daun dan pertumbuhan jamur hijau keabu-abuan di bawahnya. Umum terjadi di greenhouse dengan kelembaban tinggi.",
        "treatment": "Kurangi kelembaban dengan ventilasi yang baik, hindari penyiraman dari atas, dan aplikasikan fungisida jika diperlukan."
    },
    "Tomato___Septoria_leaf_spot": {
        "explanation": "Septoria leaf spot menyebabkan bercak bulat kecil dengan pusat abu-abu pada daun tomat. Defoliasi berat dapat mengurangi hasil.",
        "treatment": "Rotasi tanaman minimal 3 tahun, mulsa untuk mencegah splash, dan aplikasikan fungisida chlorothalonil atau tembaga."
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "explanation": "Two-spotted spider mite menyebabkan stippling kuning pada daun dan jaring halus di bawah daun. Populasi tinggi dapat menyebabkan defoliasi.",
        "treatment": "Semprot dengan air kuat untuk mengurangi populasi, gunakan mite predator alami, atau aplikasikan miticide jika infestasi berat."
    },
    "Tomato___Target_Spot": {
        "explanation": "Target spot menyebabkan bercak coklat dengan pola konsentris pada daun tomat. Penyakit ini dapat menyebar ke batang dan buah.",
        "treatment": "Aplikasikan fungisida berbasis tembaga atau chlorothalonil, tingkatkan jarak tanam, dan buang debris tanaman."
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "explanation": "TYLCV menyebabkan daun menggulung ke atas dan menguning, pertumbuhan terhambat, dan hasil sangat berkurang. Disebarkan oleh whitefly.",
        "treatment": "Kontrol whitefly dengan insektisida atau sticky traps, gunakan varietas resisten, dan buang tanaman terinfeksi untuk mencegah penyebaran."
    },
    "Tomato___Tomato_mosaic_virus": {
        "explanation": "Tomato mosaic virus menyebabkan pola mosaik hijau terang dan gelap pada daun. Dapat menyebar melalui kontak dan alat yang terkontaminasi.",
        "treatment": "Gunakan benih bebas virus, hindari merokok di dekat tanaman, dan sterilkan alat setelah digunakan pada tanaman terinfeksi."
    },
    "Tomato___healthy": {
        "explanation": "Tanaman tomat sehat dengan daun hijau gelap dan pertumbuhan buah yang baik. Tidak ada tanda-tanda penyakit atau defisiensi nutrisi.",
        "treatment": "Berikan support yang baik untuk batang, lakukan pemangkasan sucker untuk varietas indeterminate, dan pastikan kalsium cukup untuk mencegah blossom end rot."
    }
}

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()

page = st.sidebar.selectbox("Navigate", ["Prediction", "Label"], key="navigation")


if page == "Prediction":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        
        start_time = time.time()
        results = model(image)
        inference_time = time.time() - start_time
        
        probs = results[0].probs
        top_class_idx = probs.top1
        confidence = probs.top1conf.item()
        class_name = model.names[top_class_idx]
        
        st.subheader("Classification Result")
        st.write(f"**Class:** {class_name}")
        st.write(f"**Confidence:** {confidence:.4f}")
        st.write(f"**Inference Time:** {inference_time:.4f} seconds")
        
        if class_name in DISEASE_INFO:
            st.subheader("Penjelasan Penyakit")
            info = DISEASE_INFO[class_name]
            st.write(f"**Deskripsi:** {info['explanation']}")
            st.write(f"**Cara Perawatan:** {info['treatment']}")
        else:
            st.write("No explanation available for this class.")

elif page == "Label":
    st.subheader("Semua Kelas Penyakit Tanaman")
    
    for class_name, info in DISEASE_INFO.items():
        with st.expander(class_name):
            st.write(f"**Deskripsi:** {info['explanation']}")
            st.write(f"**Cara Perawatan:** {info['treatment']}")