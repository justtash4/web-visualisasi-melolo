import os, io, re, json
import pandas as pd
import altair as alt
import streamlit as st
import torch
from sklearn.feature_extraction.text import CountVectorizer
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from wordcloud import WordCloud

KAMUS_ALAY = {
    'gk': 'tidak', 'ga': 'tidak', 'gak': 'tidak', 'nggak': 'tidak', 'ngga': 'tidak', 'tdk': 'tidak', 'g': 'tidak',
    'bgt': 'banget', 'bngt': 'banget', 'bnget': 'banget',
    'bgus': 'bagus', 'bgs': 'bagus',
    'yg': 'yang', 'dgn': 'dengan', 'dg': 'dengan', 'krn': 'karena', 'karna': 'karena',
    'tp': 'tapi', 'tpi': 'tapi', 'jg': 'juga', 'jga': 'juga', 'aja': 'saja', 'aj': 'saja',
    'udh': 'sudah', 'udah': 'sudah', 'sdh': 'sudah', 'blm': 'belum', 'lg': 'lagi', 'lgi': 'lagi',
    'dr': 'dari', 'dri': 'dari', 'utk': 'untuk', 'untk': 'untuk', 'sm': 'sama', 'sma': 'sama',
    'sy': 'saya', 'aku': 'saya', 'gw': 'saya', 'gue': 'saya', 'dpt': 'dapat', 'dapet': 'dapat',
    'bkn': 'bukan', 'klo': 'kalau', 'kalo': 'kalau', 'kl': 'kalau', 'gmn': 'bagaimana',
    'trs': 'terus', 'trus': 'terus', 'skrg': 'sekarang', 'bnyk': 'banyak', 'byk': 'banyak',
    'dikit': 'sedikit', 'sdikit': 'sedikit', 'apk': 'aplikasi', 'app': 'aplikasi', 'apl': 'aplikasi',
    'mantul': 'mantap', 'mantab': 'mantap', 'mntap': 'mantap', 'mantep': 'mantap',
    'makasih': 'terima kasih', 'makasi': 'terima kasih', 'thx': 'terima kasih', 'tq': 'terima kasih',
}

def bersihkan_teks(teks):
    teks = str(teks).lower()
    teks = re.sub(r'http\S+|www\.\S+', ' ', teks)          # URL
    teks = re.sub(r'@\w+', ' ', teks)                       # mention
    teks = teks.replace('#', ' ')                           # hashtag
    teks = re.sub(r'[^a-z0-9\s]', ' ', teks)                # emoji, tanda baca, simbol
    teks = re.sub(r'([a-z])\1{2,}', r'\1', teks)            # huruf berulang 3x+ -> 1
    kata = [KAMUS_ALAY.get(k, k) for k in teks.split()]     # normalisasi alay
    return ' '.join(kata).strip()

FOLDER = os.path.dirname(os.path.abspath(__file__))
HASIL = f'{FOLDER}/hasil_tahap2'
WARNA = alt.Scale(domain=['positif', 'negatif'], range=['#2a78d6', '#e34948'])
STOPWORDS = ('yang di dan ini itu nya ya saja juga ada untuk dari dengan ke saya kalau karena sudah '
             'lagi apa atau pada jadi buat aplikasi sih deh dong nih kok pun si aku kita kami '
             'tapi sama bisa mau').split()
KOLOM_TEKS_UMUM = ['ulasan', 'teks', 'review', 'komentar', 'content', 'text', 'comment']
MAKS_BARIS = 3000

st.set_page_config(page_title='Analisis Sentimen Ulasan Melolo', layout='wide')


@st.cache_data
def baca_csv(path):
    return pd.read_csv(path, encoding='utf-8-sig')


@st.cache_data
def baca_json(path):
    with open(path) as f:
        return json.load(f)


@st.cache_resource(show_spinner='Memuat model IndoBERT...')
def muat_model():
    lokasi = 'callmelia/indobert-sentimen-melolo'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(lokasi)
    model = AutoModelForSequenceClassification.from_pretrained(lokasi).to(device).eval()
    return tok, model, device


@torch.no_grad()
def prediksi(daftar_teks, progress=None):
    """Mengembalikan label, keyakinan, probabilitas positif, probabilitas negatif (satu nilai per teks)."""
    tok, model, device = muat_model()
    id2 = {int(k): v for k, v in model.config.id2label.items()}
    i_pos = [k for k, v in id2.items() if v == 'positif'][0]
    i_neg = [k for k, v in id2.items() if v == 'negatif'][0]

    bersih = [bersihkan_teks(t) for t in daftar_teks]
    n = len(bersih)
    label, yakin = ['tidak diketahui'] * n, [0.0] * n
    p_pos, p_neg = [float('nan')] * n, [float('nan')] * n
    isi = [i for i, t in enumerate(bersih) if t]
    for a in range(0, len(isi), 32):
        idx = isi[a:a + 32]
        enc = tok([bersih[i] for i in idx], truncation=True, max_length=128, padding=True,
                  return_tensors='pt').to(device)
        p = model(**enc).logits.softmax(-1)
        for i, baris in zip(idx, p):
            k = int(baris.argmax())
            label[i], yakin[i] = id2[k], float(baris[k])
            p_pos[i], p_neg[i] = float(baris[i_pos]), float(baris[i_neg])
        if progress:
            progress.progress(min(1.0, (a + 32) / len(isi)))
    return label, yakin, p_pos, p_neg


@st.cache_data
def kata_teratas(teks, n=15):
    vec = CountVectorizer(stop_words=STOPWORDS, token_pattern=r'(?u)\b[a-z]{2,}\b', binary=True)
    X = vec.fit_transform(teks)
    total = X.sum(axis=0).A1
    d = pd.DataFrame({'kata': vec.get_feature_names_out(), 'jumlah': total})
    return d.nlargest(n, 'jumlah')


def batang_kata(d, warna):
    return (alt.Chart(d).mark_bar(color=warna, cornerRadiusEnd=4)
            .encode(x=alt.X('jumlah:Q', title='jumlah ulasan'),
                    y=alt.Y('kata:N', sort='-x', title=None),
                    tooltip=['kata', alt.Tooltip('jumlah:Q', format=',')])
            .properties(height=380))


def baca_unggahan(berkas):
    """Baca CSV (pemisah koma/titik koma otomatis) atau Excel .xlsx. Melempar ValueError kalau gagal."""
    nama = berkas.name.lower()
    if nama.endswith('.csv'):
        mentah = berkas.getvalue()
        if not mentah.strip():
            raise ValueError('File CSV kosong.')
        for enc in ('utf-8-sig', 'latin-1'):
            try:
                return pd.read_csv(io.BytesIO(mentah), sep=None, engine='python', encoding=enc)
            except UnicodeDecodeError:
                continue
        raise ValueError('Encoding file tidak dikenali. Simpan ulang sebagai CSV UTF-8.')
    if nama.endswith('.xlsx'):
        return pd.read_excel(berkas, engine='openpyxl')
    raise ValueError('Format file harus .csv atau .xlsx.')


def buat_wordcloud(teks_list, colormap):
    gabung = ' '.join(teks_list)
    if len(gabung.split()) < 3:
        return None
    try:
        wc = WordCloud(width=700, height=380, background_color='white', colormap=colormap,
                       stopwords=set(STOPWORDS), max_words=80, collocations=False).generate(gabung)
    except ValueError:
        return None
    return wc.to_image()


def tampilkan_dashboard(hasil, kolom):
    sah = hasil[hasil['prediksi'].isin(['positif', 'negatif'])]
    if sah.empty:
        st.warning('Tidak ada ulasan valid untuk divisualisasikan.')
        return
    hitung = sah['prediksi'].value_counts()
    jml = pd.DataFrame({'sentimen': ['positif', 'negatif'],
                        'jumlah': [int(hitung.get('positif', 0)), int(hitung.get('negatif', 0))]})
    jml['persen'] = jml['jumlah'] / jml['jumlah'].sum()

    st.subheader('Ringkasan sentimen')
    a, b, c = st.columns(3)
    a.metric('Total ulasan dianalisis', f'{len(sah):,}')
    b.metric('Positif', f'{jml.jumlah[0]:,}', f'{jml.persen[0]:.1%}', delta_color='off')
    c.metric('Negatif', f'{jml.jumlah[1]:,}', f'{jml.persen[1]:.1%}', delta_color='off')

    kiri, kanan = st.columns(2)
    with kiri:
        st.caption('Proporsi sentimen (pie chart)')
        st.altair_chart(
            alt.Chart(jml).mark_arc(innerRadius=55).encode(
                theta='jumlah:Q',
                color=alt.Color('sentimen:N', scale=WARNA, title=None, legend=alt.Legend(orient='bottom')),
                tooltip=['sentimen', alt.Tooltip('jumlah:Q', format=','),
                         alt.Tooltip('persen:Q', format='.1%')]
            ).properties(height=300), width='stretch')
    with kanan:
        st.caption('Jumlah ulasan per sentimen (bar chart)')
        st.altair_chart(
            alt.Chart(jml).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X('sentimen:N', title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y('jumlah:Q', title='jumlah ulasan'),
                color=alt.Color('sentimen:N', scale=WARNA, legend=None),
                tooltip=['sentimen', alt.Tooltip('jumlah:Q', format=',')]
            ).properties(height=300), width='stretch')

    st.subheader('WordCloud kata yang sering muncul')
    bersih = sah[kolom].astype(str).map(bersihkan_teks)
    w1, w2 = st.columns(2)
    for kolom_ui, s, cmap in [(w1, 'positif', 'Blues'), (w2, 'negatif', 'Reds')]:
        with kolom_ui:
            st.caption(f'Ulasan {s}')
            gambar = buat_wordcloud(bersih[sah['prediksi'] == s].tolist(), cmap)
            if gambar is None:
                st.info(f'Data ulasan {s} terlalu sedikit untuk membuat WordCloud.')
            else:
                st.image(gambar)


st.title('Analisis Sentimen Ulasan Aplikasi Melolo')
st.caption('Model: IndoBERT (indobenchmark/indobert-base-p1) yang di-fine-tune. '
           'Label data latih berasal dari rating: bintang 5 = positif, bintang 1 = negatif.')

tab_data, tab_eval, tab_coba, tab_file = st.tabs(
    ['Ringkasan Data', 'Evaluasi Model', 'Coba Prediksi', 'Analisis File'])

with tab_data:
    df = baca_csv(f'{FOLDER}/dataset_seimbang_melolo.csv').dropna(subset=['teks_bersih'])
    jumlah = df['sentimen'].value_counts()
    k = st.columns(4)
    k[0].metric('Total ulasan', f'{len(df):,}')
    k[1].metric('Positif (bintang 5)', f'{jumlah.get("positif", 0):,}')
    k[2].metric('Negatif (bintang 1)', f'{jumlah.get("negatif", 0):,}')
    k[3].metric('Median kata per ulasan', f'{df["jumlah_kata"].median():.0f}')
    st.info('Dataset ini sudah diseimbangkan, jadi perbandingan 50:50 bukan gambaran '
            'proporsi ulasan asli di toko aplikasi.')

    kiri, kanan = st.columns(2)
    for kolom, s, warna in [(kiri, 'positif', '#2a78d6'), (kanan, 'negatif', '#e34948')]:
        with kolom:
            st.subheader(f'Kata tersering: {s}')
            st.altair_chart(batang_kata(kata_teratas(df.loc[df.sentimen == s, 'teks_bersih']), warna),
                            width='stretch')

    st.subheader('Panjang ulasan')
    kelompok = ['1-3', '4-7', '8-15', '16-30', '31+']
    panjang = (df.assign(kata=pd.cut(df['jumlah_kata'], [0, 3, 7, 15, 30, 10**6], labels=kelompok).astype(str))
               .groupby(['kata', 'sentimen']).size().reset_index(name='jumlah'))
    st.altair_chart(
        alt.Chart(panjang).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X('kata:N', sort=kelompok, title='jumlah kata', axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset('sentimen:N', sort=['positif', 'negatif']),
            y=alt.Y('jumlah:Q', title='jumlah ulasan'),
            color=alt.Color('sentimen:N', scale=WARNA, title=None, legend=alt.Legend(orient='top')),
            tooltip=['sentimen', 'kata', alt.Tooltip('jumlah:Q', format=',')]),
        width='stretch')

    st.subheader('Jelajahi ulasan')
    a, b = st.columns([1, 3])
    pilih = a.selectbox('Sentimen', ['semua', 'positif', 'negatif'])
    cari = b.text_input('Cari kata')
    t = df if pilih == 'semua' else df[df.sentimen == pilih]
    if cari:
        t = t[t['teks'].str.contains(cari, case=False, regex=False, na=False)]
    st.caption(f'{len(t):,} ulasan cocok, ditampilkan maksimal 200.')
    st.dataframe(t[['teks', 'sentimen', 'rating']].head(200), hide_index=True, width='stretch')

with tab_eval:
    m = baca_json(f'{HASIL}/metrik.json')
    uji = baca_csv(f'{HASIL}/prediksi_test.csv')
    st.caption(f'Diukur pada {len(uji):,} ulasan data test (tidak dipakai saat training).')
    k = st.columns(4)
    for kolom, (nama, kunci) in zip(k, [('Akurasi', 'accuracy'), ('Presisi', 'precision'),
                                        ('Recall', 'recall'), ('F1-score', 'f1')]):
        selisih = (m['indobert'][kunci] - m['baseline'][kunci]) * 100
        kolom.metric(nama, f'{m["indobert"][kunci]:.2%}', f'{selisih:+.2f} poin vs baseline')

    st.subheader('Perbandingan model')
    banding = pd.DataFrame([m['baseline'], m['indobert']],
                           index=['TF-IDF + Logistic Regression', 'IndoBERT'])
    st.dataframe(banding.style.format('{:.2%}'), width='stretch')

    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader('Confusion matrix')
        cm = uji.groupby(['sentimen', 'prediksi']).size().reset_index(name='jumlah')
        dasar = alt.Chart(cm).encode(
            x=alt.X('prediksi:N', title='prediksi model', axis=alt.Axis(labelAngle=0)),
            y=alt.Y('sentimen:N', title='label asli'))
        kotak = dasar.mark_rect(stroke='white', strokeWidth=2).encode(
            color=alt.Color('jumlah:Q', scale=alt.Scale(range=['#cde2fb', '#0d366b']), legend=None),
            tooltip=['sentimen', 'prediksi', 'jumlah'])
        angka = dasar.mark_text(fontSize=20).encode(
            text=alt.Text('jumlah:Q', format=','),
            color=alt.condition(alt.datum.jumlah > cm['jumlah'].max() / 2,
                                alt.value('white'), alt.value('black')))
        st.altair_chart((kotak + angka).properties(height=300), width='stretch')
    with kanan:
        st.subheader('Loss per epoch')
        r = pd.DataFrame(m['riwayat']).melt('epoch', ['train_loss', 'val_loss'], 'jenis', 'loss')
        st.altair_chart(
            alt.Chart(r).mark_line(point=alt.OverlayMarkDef(size=80), strokeWidth=2).encode(
                x=alt.X('epoch:O', axis=alt.Axis(labelAngle=0)), y='loss:Q',
                color=alt.Color('jenis:N', title=None, legend=alt.Legend(orient='top'),
                                scale=alt.Scale(range=['#1baf7a', '#4a3aa7'])),
                tooltip=['jenis', 'epoch', alt.Tooltip('loss:Q', format='.4f')]
            ).properties(height=300), width='stretch')

    st.subheader('Ulasan yang salah diprediksi')
    salah = uji[uji.sentimen != uji.prediksi].sort_values('keyakinan', ascending=False)
    st.caption(f'{len(salah):,} ulasan. Sebagian tampak karena rating tidak sesuai isi ulasan.')
    st.dataframe(salah[['teks', 'sentimen', 'prediksi', 'keyakinan']], hide_index=True, width='stretch')

with tab_coba:
    kalimat = st.text_area('Tulis ulasan', placeholder='contoh: ceritanya seru tapi iklannya kebanyakan')
    if st.button('Analisis', type='primary'):
        if not kalimat.strip():
            st.warning('Teks masih kosong. Tulis ulasan dulu.')
        else:
            label, yakin, p_pos, p_neg = prediksi([kalimat])
            if label[0] == 'tidak diketahui':
                st.warning('Tulis kalimat yang mengandung huruf atau angka.')
            else:
                kotak = st.success if label[0] == 'positif' else st.error
                kotak(f'Sentimen: **{label[0].upper()}** (keyakinan {yakin[0]:.1%})')
                st.write('**Probabilitas tiap kelas**')
                st.progress(p_pos[0], text=f'Positif: {p_pos[0]:.1%}')
                st.progress(p_neg[0], text=f'Negatif: {p_neg[0]:.1%}')
    st.caption('Model hanya mengenal positif dan negatif. Kalimat netral atau campuran bisa salah, '
               'meskipun keyakinannya tinggi.')

with tab_file:
    st.write('Upload file **CSV atau Excel (.xlsx)** berisi ulasan, lalu klik prediksi. '
             'Hasil, dashboard, dan tombol download muncul otomatis.')
    berkas = st.file_uploader('File ulasan', type=['csv', 'xlsx'])

    if berkas is None:
        st.session_state.pop('hasil', None)
        st.session_state.pop('kunci_file', None)
    else:
        kunci = (berkas.name, berkas.size)
        if st.session_state.get('kunci_file') != kunci:   # file baru -> hapus hasil lama
            st.session_state['kunci_file'] = kunci
            st.session_state.pop('hasil', None)

        try:
            baru = baca_unggahan(berkas)
        except Exception as e:
            st.error(f'File tidak bisa dibaca: {e}')
            baru = None

        if baru is not None:
            baru = baru.dropna(how='all').reset_index(drop=True)
            if baru.empty or len(baru.columns) == 0:
                st.error('File tidak berisi data.')
            else:
                kolom_list = [str(c) for c in baru.columns]
                baru.columns = kolom_list
                tebak = next((i for i, c in enumerate(kolom_list) if c.strip().lower() in KOLOM_TEKS_UMUM), 0)
                kolom = st.selectbox('Kolom yang berisi teks ulasan', kolom_list, index=tebak)

                seri = baru[kolom]
                kosong = seri.isna() | (seri.astype(str).str.strip() == '')
                if pd.api.types.is_numeric_dtype(seri):
                    st.error(f'Kolom "{kolom}" berisi angka, bukan teks. Pilih kolom ulasan yang benar.')
                elif kosong.all():
                    st.error(f'Kolom "{kolom}" kosong semua. Pilih kolom lain.')
                else:
                    st.caption(f'{len(baru):,} baris terbaca.')
                    if kosong.any():
                        st.warning(f'{int(kosong.sum())} baris kosong di kolom "{kolom}" akan dilewati.')
                    if len(baru) > MAKS_BARIS:
                        st.error(f'Maksimal {MAKS_BARIS:,} baris per proses. Kurangi jumlah baris di file.')
                    else:
                        st.dataframe(baru.head(5), hide_index=True, width='stretch')
                        if st.button('Prediksi semua', type='primary'):
                            hasil = baru.copy()
                            bar = st.progress(0.0, text='Memprediksi...')
                            label, yakin, p_pos, p_neg = prediksi(
                                seri.fillna('').astype(str).tolist(), progress=bar)
                            bar.empty()
                            hasil['prediksi'], hasil['keyakinan'] = label, yakin
                            hasil['prob_positif'], hasil['prob_negatif'] = p_pos, p_neg
                            st.session_state['hasil'] = hasil
                            st.session_state['kolom_teks'] = kolom

    if 'hasil' in st.session_state:
        hasil, kolom_teks = st.session_state['hasil'], st.session_state['kolom_teks']
        st.divider()
        st.subheader('Hasil prediksi')
        st.dataframe(hasil.head(200), hide_index=True, width='stretch')
        st.caption(f'Pratinjau {min(200, len(hasil)):,} dari {len(hasil):,} baris.')
        st.download_button('Download hasil (CSV)', hasil.to_csv(index=False).encode('utf-8-sig'),
                           'hasil_prediksi.csv', 'text/csv')
        st.divider()
        tampilkan_dashboard(hasil, kolom_teks)
