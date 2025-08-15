import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA, FastICA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from obspy import Trace, Stream, UTCDateTime
from scipy.signal import resample_poly
import tensorflow as tf
from tensorflow.keras import layers, models

st.set_page_config(page_title="Seismic ML App", layout="wide")
st.title("🌍 Seismic Data Analysis with PCA, ICA, SVM, GAN & LSTM")

# --- File Uploads ---
col1, col2, col3 = st.columns(3)
with col1:
    uploaded_fas = st.file_uploader("Upload ESM_flatfile_FAS.csv", type="csv")
with col2:
    uploaded_sa = st.file_uploader("Upload ESM_flatfile_SA.csv", type="csv")
with col3:
    uploaded_sd = st.file_uploader("Upload ESM_flatfile_SD.csv", type="csv")

if uploaded_fas and uploaded_sa and uploaded_sd:
    df_fas = pd.read_csv(uploaded_fas, delimiter=';', nrows=50)
    df_sa = pd.read_csv(uploaded_sa, delimiter=';', nrows=50)
    df_sd = pd.read_csv(uploaded_sd, delimiter=';', nrows=50)

    df_merged = pd.merge(pd.merge(df_fas, df_sa, on='event_id'), df_sd, on='event_id')

    # Convert to ObsPy Stream
    stream = Stream()
    for _, row in df_merged.iterrows():
        waveform_data = [row[col] for col in df_merged.columns if col.startswith('rotD00_T')]
        if not waveform_data:
            continue
        trace = Trace()
        trace.data = np.array(waveform_data, dtype=float)
        trace.stats.starttime = UTCDateTime(row['event_time_x'])
        stream.append(trace)

    st.success(f"✅ {len(stream)} traces loaded")

    # --- Plot original trace ---
    st.subheader("📊 Plot of First Trace")
    if len(stream) > 0:
        fig0, ax0 = plt.subplots()
        ax0.plot(stream[0].data)
        ax0.set_title("First Seismic Trace")
        st.pyplot(fig0)

    # Convert to numpy
    X = np.array([tr.data for tr in stream])

    # --- Preprocessing ---
    target_length = 1000
    def resample_data(data, target_length):
        return resample_poly(data, target_length, len(data))

    X_resampled = np.array([resample_data(d, target_length) for d in X])

    imputer = SimpleImputer(strategy='mean')
    X_imputed = imputer.fit_transform(X_resampled)

    scaler_mm = MinMaxScaler()
    X_scaled_mm = scaler_mm.fit_transform(X_imputed)

    scaler_std = StandardScaler()
    X_scaled_std = scaler_std.fit_transform(X_imputed)

    # --- PCA + Real Data Visualization ---
    st.subheader("🔍 PCA vs Real Seismic Data")
    pca = PCA(n_components=2)
    X_reduced = pca.fit_transform(X_scaled_std)

    # Resample each trace data to target_length=1000
    real_data = np.array([resample_data(trace.data, target_length) for trace in stream])
# Now apply imputer transform to the resampled data
    real_data_imputed = imputer.transform(real_data)

    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(12, 5))
    ax4a.scatter(X_reduced[:, 0], X_reduced[:, 1], label='PCA Reduced', alpha=0.7)
    ax4a.set_title('PCA of Seismic Data')
    ax4a.set_xlabel('PC1')
    ax4a.set_ylabel('PC2')

    if real_data_imputed.shape[1] >= 2:
        ax4b.scatter(real_data_imputed[:, 0], real_data_imputed[:, 1], label='Real Data', color='orange', alpha=0.7)
        ax4b.set_title('Real Seismic Data')
        ax4b.set_xlabel('Feature 1')
        ax4b.set_ylabel('Feature 2')

    st.pyplot(fig4)

    # --- Train-test split ---
    X_train, X_test = train_test_split(X_scaled_mm, test_size=0.2, random_state=42)

    # --- PCA Explained Variance ---
    st.subheader("🔍 PCA - Explained Variance")
    pca_full = PCA().fit(X_train)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)

    fig, ax = plt.subplots()
    ax.plot(cum_var, marker='o')
    ax.set_title("Cumulative Explained Variance by PCA Components")
    ax.set_xlabel("Components")
    ax.set_ylabel("Cumulative Variance")
    st.pyplot(fig)

    # --- ICA Visualization ---
    st.subheader("🔍 ICA - 2D Projection")
    ica = FastICA(n_components=2, random_state=42)
    X_ica = ica.fit_transform(X_scaled_mm)

    fig2, ax2 = plt.subplots()
    ax2.scatter(X_ica[:, 0], X_ica[:, 1], c='green', alpha=0.5)
    ax2.set_title("ICA Projection (2D)")
    ax2.set_xlabel("IC1")
    ax2.set_ylabel("IC2")
    st.pyplot(fig2)

    # --- SVM Classification ---
    st.subheader("🤖 SVM Classification")
    svm_labels = np.array([1]*(len(X_train)//2) + [0]*(len(X_train) - len(X_train)//2))
    svm_model = SVC(kernel='rbf', gamma='scale')
    svm_model.fit(X_train, svm_labels)
    predictions = svm_model.predict(X_test)
    acc = accuracy_score(np.array([1]*(len(X_test)//2) + [0]*(len(X_test) - len(X_test)//2)), predictions)
    st.info(f"SVM Accuracy: **{acc:.2f}**")

    # --- LSTM Classification ---
    st.subheader("🧐 LSTM Classification")
    X_lstm = X_scaled_std.reshape((X_scaled_std.shape[0], X_scaled_std.shape[1], 1))
    y_lstm = np.array([1]*(X_lstm.shape[0]//2) + [0]*(X_lstm.shape[0] - X_lstm.shape[0]//2))

    X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm = train_test_split(X_lstm, y_lstm, test_size=0.2, random_state=42)

    model_lstm = models.Sequential([
    layers.LSTM(32, input_shape=(X_lstm.shape[1], 1)),
    layers.Dense(1, activation='sigmoid')
      ] )
    model_lstm.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    with st.spinner("Training LSTM..."):
        model_lstm.fit(X_train_lstm, y_train_lstm, epochs=3, batch_size=32, verbose=0)
    lstm_loss, lstm_acc = model_lstm.evaluate(X_test_lstm, y_test_lstm)
    st.success(f"LSTM Accuracy: **{lstm_acc:.2f}**")
    
    # --- GAN Generation & Visualization ---
    st.subheader("🧬 GAN Signal Generation")

    def build_generator(latent_dim):
        model = models.Sequential([
            layers.Dense(128, activation='relu', input_dim=latent_dim),
            layers.Dense(256, activation='relu'),
            layers.Dense(512, activation='relu'),
            layers.Dense(X_scaled_std.shape[1], activation='tanh')
        ])
        return model

    def build_discriminator(input_shape):
        model = models.Sequential([
            layers.Dense(512, activation='relu', input_shape=input_shape),
            layers.Dense(256, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        return model

    latent_dim = 100
    generator = build_generator(latent_dim)
    discriminator = build_discriminator((X_scaled_std.shape[1],))
    discriminator.compile(optimizer='adam', loss='binary_crossentropy')

    gan_input = layers.Input(shape=(latent_dim,))
    gan_output = discriminator(generator(gan_input))
    gan = models.Model(gan_input, gan_output)
    gan.compile(optimizer='adam', loss='binary_crossentropy')

    for epoch in range(100):
        noise = np.random.normal(0, 1, (32, latent_dim))
        gen_data = generator.predict(noise)
        real_batch = X_scaled_std[np.random.randint(0, X_scaled_std.shape[0], 32)]

        discriminator.train_on_batch(real_batch, np.ones((32, 1)))
        discriminator.train_on_batch(gen_data, np.zeros((32, 1)))
        gan.train_on_batch(noise, np.ones((32, 1)))

    # --- Visualize Generated Signal ---
    st.subheader("📎 Sample GAN-Generated Waveform")
    generated_signal = generator.predict(np.random.normal(0, 1, (1, latent_dim)))[0]

    fig3, ax3 = plt.subplots()
    ax3.plot(generated_signal, color='purple')
    ax3.set_title("Sample GAN-Generated Waveform")
    st.pyplot(fig3)

    # --- User Input for Prediction ---
    st.subheader("🧪 Try Your Own Prediction")
    test_index = st.slider("Pick a test sample index", 0, len(X_test)-1, 0)
    st.line_chart(X_test[test_index])

    pred_svm = svm_model.predict([X_test[test_index]])[0]
    pred_lstm = model_lstm.predict(X_test_lstm[test_index].reshape(1, X_test_lstm.shape[1], 1))[0][0]

    st.markdown(f"**SVM Prediction:** {'🌋 Earthquake' if pred_svm==1 else '✅ Non-Earthquake'}")
    st.markdown(f"**LSTM Prediction:** {'🌋 Earthquake' if pred_lstm > 0.5 else '✅ Non-Earthquake'}")
