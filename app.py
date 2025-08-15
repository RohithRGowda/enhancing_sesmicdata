import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from obspy import Trace, Stream, UTCDateTime
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA, FastICA
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from scipy.signal import resample_poly
import tensorflow as tf
from tensorflow.keras import layers, models

# === Helper functions ===

def load_csv(file):
    try:
        # Load CSV with semicolon delimiter, limited rows for performance
        df = pd.read_csv(file, delimiter=';', nrows=50)
        st.success(f"Loaded {file.name} with shape {df.shape}")
        return df
    except Exception as e:
        st.error(f"Error loading CSV '{file.name}': {e}")
        return None

def create_obspy_stream(df_combined):
    stream = Stream()
    waveform_cols = [c for c in df_combined.columns if c.startswith('rotD00_T')]
    for idx, row in df_combined.iterrows():
        # Skip rows without waveform data
        waveform_data = [row[c] for c in waveform_cols if pd.notna(row[c])]
        if len(waveform_data) == 0:
            continue

        try:
            trace = Trace()
            trace.stats.network = row.get('network_code', 'XX')
            trace.stats.station = str(row.get('station_code', 'XXX'))
            trace.stats.location = str(row.get('location_code', '00'))
            freq = row.get('frequency_hz', row.get('Frequency', '00'))
            trace.stats.channel = f"{row.get('V_channel_code', 'XX')}_{freq}"

            # Safe event_time handling
            event_time = row.get('event_time_x')
            if pd.notna(event_time):
                trace.stats.starttime = UTCDateTime(event_time)
            else:
                trace.stats.starttime = UTCDateTime()

            trace.data = np.array(waveform_data, dtype=float)

            # Add SAC headers if available
            trace.stats.sac = {
                'epi_dist': row.get('epi_dist', np.nan),
                'epi_az': row.get('epi_az', np.nan),
                'JB_dist': row.get('JB_dist', np.nan),
                'rup_dist': row.get('rup_dist', np.nan),
                'Rx_dist': row.get('Rx_dist', np.nan),
                'Ry0_dist': row.get('Ry0_dist', np.nan),
                'instrument_type_code': row.get('instrument_type_code', None),
                'late_triggered_flag_01': row.get('late_triggered_flag_01', None),
                'V_channel_code': row.get('V_channel_code', None),
                'V_azimuth_deg': row.get('V_azimuth_deg', np.nan),
                'V_hp': row.get('V_hp', np.nan),
                'V_lp': row.get('V_lp', np.nan),
                'U_pga': row.get('U_pga', np.nan),
                'U_pgv': row.get('U_pgv', np.nan),
                'U_pgd': row.get('U_pgd', np.nan),
                'U_T90': row.get('U_T90', np.nan),
                'U_housner': row.get('U_housner', np.nan),
                'U_ia': row.get('U_ia', np.nan),
                'U_CAV': row.get('U_CAV', np.nan),
                'U_T0_010': UTCDateTime(event_time) if pd.notna(event_time) else UTCDateTime(),
            }

            stream.append(trace)
        except Exception as e:
            st.warning(f"Skipped row {idx} due to error: {e}")
            continue
    return stream

def plot_trace(trace, title="Waveform Plot"):
    plt.figure(figsize=(10, 4))
    plt.plot(trace.data, color='black')
    plt.title(title)
    plt.xlabel("Sample Index")
    plt.ylabel("Amplitude")
    st.pyplot(plt.gcf())
    plt.close()

def resample_trace_data(data, target_len=1000):
    # Resample or interpolate to fixed length target_len
    if len(data) == target_len:
        return data.astype(float)
    else:
        return resample_poly(data, target_len, len(data)).astype(float)

def generate_dummy_labels(n_samples, method='half'):
    # Generate dummy binary labels for classification
    if method == 'half':
        # first half 1, second half 0
        return np.array([1 if i < n_samples//2 else 0 for i in range(n_samples)])
    elif method == 'random':
        # random 0 or 1
        return np.random.randint(0, 2, n_samples)
    else:
        # all ones by default
        return np.ones(n_samples)

# === Streamlit UI ===

st.title("Seismic Data Analysis Interactive App")

st.markdown("""
Upload your CSV files for FAS, SA, and SD seismic data (semicolon `;` separated).  
The app will merge, preprocess, and analyze waveforms using ObsPy, PCA, ICA, SVM, and GAN.
""")

# File uploads
fas_file = st.file_uploader("Upload ESM_flatfile_FAS.csv", type=['csv'])
sa_file = st.file_uploader("Upload ESM_flatfile_SA.csv", type=['csv'])
sd_file = st.file_uploader("Upload ESM_flatfile_SD.csv", type=['csv'])

if fas_file and sa_file and sd_file:
    df_fas = load_csv(fas_file)
    df_sa = load_csv(sa_file)
    df_sd = load_csv(sd_file)

    if df_fas is not None and df_sa is not None and df_sd is not None:
        # Merge datasets on event_id
        try:
            df_merged = pd.merge(df_fas, df_sa, on='event_id', how='inner')
            df_combined = pd.merge(df_merged, df_sd, on='event_id', how='inner')
            st.success("CSV files loaded and merged successfully!")
        except Exception as e:
            st.error(f"Error merging CSV files: {e}")
            st.stop()

        # Build ObsPy Stream from combined dataframe
        stream = create_obspy_stream(df_combined)
        st.write(f"Created ObsPy Stream with {len(stream)} traces.")

        if len(stream) == 0:
            st.warning("No valid traces found in data after processing.")
        else:
            # Select and plot a trace
            trace_index = st.slider("Select Trace Index to Plot", 0, len(stream)-1, 0)
            plot_trace(stream[trace_index], title=f"Waveform for Trace Index {trace_index}")

            # === PCA Section ===
            if st.checkbox("Run PCA on waveform data"):
                # Dynamically select number of components
                max_components = min(len(stream), 10)
                n_components = st.slider("Select number of PCA components", 1, max_components, 2)

                X = np.array([trace.data for trace in stream], dtype=float)
                imputer = SimpleImputer(strategy='mean')
                X_imputed = imputer.fit_transform(X)
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X_imputed)

                pca = PCA(n_components=n_components)
                X_pca = pca.fit_transform(X_scaled)

                st.write(f"Explained Variance Ratio: {pca.explained_variance_ratio_}")

                plt.figure(figsize=(8,5))
                if n_components >= 2:
                    plt.scatter(X_pca[:, 0], X_pca[:, 1], c='blue', alpha=0.6)
                    plt.xlabel("PC1")
                    plt.ylabel("PC2")
                else:
                    plt.plot(X_pca[:, 0], 'o-', color='blue')
                    plt.ylabel("PC1")
                plt.title(f"PCA Result ({n_components} components)")
                st.pyplot(plt.gcf())
                plt.close()

                plt.figure()
                plt.plot(np.cumsum(pca.explained_variance_ratio_), marker='o')
                plt.title("PCA Explained Variance Ratio")
                plt.xlabel("Number of Components")
                plt.ylabel("Cumulative Explained Variance")
                plt.grid(True)
                st.pyplot(plt.gcf())
                plt.close()

            # === ICA Section ===
            if st.checkbox("Run ICA on waveform data"):
                target_len = 100
                # Resample traces to fixed length
                X_augmented = np.array([resample_trace_data(trace.data, target_len) for trace in stream])
                noise = np.random.normal(0, 0.1, size=X_augmented.shape)
                X_real = X_augmented + noise

                imputer = SimpleImputer(strategy='mean')
                X_aug_imputed = imputer.fit_transform(X_augmented)
                X_real_imputed = imputer.transform(X_real)

                ica = FastICA(n_components=2, random_state=42)
                X_aug_ica = ica.fit_transform(X_aug_imputed)
                X_real_ica = ica.transform(X_real_imputed)

                fig, axes = plt.subplots(1, 3, figsize=(15,5))
                axes[0].scatter(X_real[:, 0], X_real[:, 1], color='orange')
                axes[0].set_title('Real Data with Noise')
                axes[1].scatter(X_real_ica[:, 0], X_real_ica[:, 1], color='blue')
                axes[1].set_title('ICA on Real Data')
                axes[2].scatter(X_aug_ica[:, 0], X_aug_ica[:, 1], color='green')
                axes[2].set_title('ICA on Augmented Data')
                st.pyplot(fig)
                plt.close(fig)

            # === SVM Classification Section ===
            if st.checkbox("Run SVM classification"):
                # Prepare data for classification
                X = np.array([trace.data for trace in stream], dtype=float)
                y = generate_dummy_labels(len(X), method='half')

                imputer = SimpleImputer(strategy='mean')
                X_imputed = imputer.fit_transform(X)
                scaler = MinMaxScaler()
                X_scaled = scaler.fit_transform(X_imputed)

                X_train, X_test, y_train, y_test = train_test_split(
                    X_scaled, y, test_size=0.25, random_state=42)

                svm = SVC(kernel='linear')
                svm.fit(X_train, y_train)
                y_pred = svm.predict(X_test)

                acc = accuracy_score(y_test, y_pred)
                st.write(f"SVM Classification Accuracy: {acc:.2f}")
                svm_model = SVC(kernel='rbf', probability=True)
                svm_model.fit(X_train, y_train)

# 👇 INSERT YOUR BLOCK HERE
                y_pred = svm_model.predict(X_test)
                y_proba = svm_model.predict_proba(X_test)

# Prepare results for display
                results = []
                for i in range(len(X_test)):
                    predicted_label = y_pred[i]
                    earthquake_prob = y_proba[i][1]
                    non_earthquake_prob = y_proba[i][0]
                    label_str = "🌍 EARTHQUAKE" if predicted_label == 1 else "✅ NON-EARTHQUAKE"

                    results.append({
                        "Waveform #": i + 1,
                        "Prediction": label_str,
                        "Earthquake Confidence (%)": round(earthquake_prob * 100, 2),
                        "Non-Earthquake Confidence (%)": round(non_earthquake_prob * 100, 2)
    })

# Display results in Streamlit table
                st.subheader("🧠 Earthquake Prediction Results")
                results_df = pd.DataFrame(results)
                st.dataframe(results_df)

# Download button
                csv = results_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Prediction Results as CSV",
                    data=csv,
                    file_name='earthquake_predictions.csv',
                    mime='text/csv',
                )
            # === GAN Section ===
            if st.checkbox("Run simple GAN to generate waveform-like data"):

                latent_dim = 10
                epochs = st.slider("GAN Training Epochs", 100, 1000, 300, step=100)
                batch_size = 16

                # Prepare training data
                X = np.array([resample_trace_data(trace.data, 100) for trace in stream])
                X = X.astype(np.float32)

                # Define GAN models
                def build_generator():
                    model = models.Sequential([
                        layers.Dense(64, activation='relu', input_dim=latent_dim),
                        layers.Dense(128, activation='relu'),
                        layers.Dense(100, activation='tanh')  # Output length matches waveform length
                    ])
                    return model

                def build_discriminator():
                    model = models.Sequential([
                        layers.Dense(128, activation='relu', input_shape=(100,)),
                        layers.Dense(64, activation='relu'),
                        layers.Dense(1, activation='sigmoid')
                    ])
                    return model

                generator = build_generator()
                discriminator = build_discriminator()
                discriminator.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
                discriminator.trainable = False

                gan_input = layers.Input(shape=(latent_dim,))
                generated_waveform = generator(gan_input)
                gan_output = discriminator(generated_waveform)
                gan = models.Model(gan_input, gan_output)
                gan.compile(optimizer='adam', loss='binary_crossentropy')

                # Training GAN
                st.info("Training GAN. Please wait...")
                progress_bar = st.progress(0)

                half_batch = batch_size // 2
                for epoch in range(epochs):
                    # Select random real samples
                    idx = np.random.randint(0, X.shape[0], half_batch)
                    real_samples = X[idx]

                    # Generate fake samples
                    noise = np.random.normal(0, 1, (half_batch, latent_dim))
                    fake_samples = generator.predict(noise, verbose=0)

                    # Train discriminator
                    d_loss_real = discriminator.train_on_batch(real_samples, np.ones((half_batch, 1)))
                    d_loss_fake = discriminator.train_on_batch(fake_samples, np.zeros((half_batch, 1)))
                    d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)

                    # Train generator
                    noise = np.random.normal(0, 1, (batch_size, latent_dim))
                    valid_y = np.ones((batch_size, 1))
                    g_loss = gan.train_on_batch(noise, valid_y)

                    # Update progress bar
                    if epoch % (epochs // 100) == 0 or epoch == epochs - 1:
                        progress_bar.progress(int((epoch + 1) / epochs * 100))

                st.success(f"GAN training complete after {epochs} epochs.")

                # Generate some synthetic waveforms
                noise = np.random.normal(0, 1, (5, latent_dim))
                gen_samples = generator.predict(noise)

                # Plot generated waveforms
                fig, axs = plt.subplots(5, 1, figsize=(10, 10))
                for i in range(5):
                    axs[i].plot(gen_samples[i])
                    axs[i].set_title(f"Generated Waveform {i+1}")
                st.pyplot(fig)
                plt.close(fig)

else:
    st.info("Please upload all three CSV files to proceed.")

