import matplotlib
matplotlib.use('Agg')

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import cv2

from os import walk
from os.path import join, exists
from tqdm import tqdm

INPUT_DIR = 'training/'
OUTPUT_DIR = 'stacked-melspectro-images'


# ---------------------------------------------------
# Generate Chromagram
# ---------------------------------------------------
def generate_chromagram(wav_file, sr):

    chroma = librosa.feature.chroma_stft(
        y=wav_file,
        sr=sr,
        hop_length=512
    )

    # Normalize between 0-255
    chroma = cv2.normalize(
        chroma,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return chroma.astype(np.uint8)


# ---------------------------------------------------
# Generate Recurrence Plot
# ---------------------------------------------------
def generate_recurrence_plot(wav_file):

    # Extract MFCC features
    mfcc = librosa.feature.mfcc(
        y=wav_file,
        sr=22050,
        n_mfcc=20
    )

    # Compute recurrence matrix
    recurrence = librosa.segment.recurrence_matrix(
        mfcc,
        mode='affinity',
        sym=True
    )

    # Normalize to 0-255
    recurrence = cv2.normalize(
        recurrence,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return recurrence.astype(np.uint8)

def generate_mel_spectrogram(wav_file, sr):

    mel = librosa.feature.melspectrogram(
        y=wav_file,
        sr=sr,
        n_mels=128
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)

    mel_db = cv2.normalize(
        mel_db,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return mel_db.astype(np.uint8)
# ---------------------------------------------------
# Resize Feature Maps
# ---------------------------------------------------
def resize_feature(feature, size=(224, 224)):

    resized = cv2.resize(feature, size)

    return resized


# ---------------------------------------------------
# Generate Stacked Image
# ---------------------------------------------------
def generate_stacked_image(wav_file, sr, filename):

    # Generate features
    chroma = generate_chromagram(wav_file, sr)

    recurrence = generate_recurrence_plot(wav_file)

    # Resize both
    chroma = resize_feature(chroma)

    recurrence = resize_feature(recurrence)

    # Third channel (duplicate chroma or recurrence)
    mel = generate_mel_spectrogram(wav_file, sr)

    mel = resize_feature(mel)

    third_channel = mel

    # Stack channels
    stacked = np.stack(
        (chroma, recurrence, third_channel),
        axis=-1
    )

    # Save image
    stacked_bgr = cv2.cvtColor(
        stacked,
        cv2.COLOR_RGB2BGR
    )

    cv2.imwrite(filename, stacked_bgr)


# ---------------------------------------------------
# Output Name
# ---------------------------------------------------
def get_output_name(filename, output_dir=OUTPUT_DIR):

    filename = filename.split('.')[0] + '.png'

    return output_dir + '/' + filename


# ---------------------------------------------------
# Main
# ---------------------------------------------------
if __name__ == "__main__":
    print("script started")

    for path, dirs, files in walk(INPUT_DIR):
        print("current path:", path)
        print("files found:", files)

        for filename in tqdm(files):

            if filename.endswith('.wav'):

                output_name = get_output_name(filename)

                if exists(output_name):
                    continue

                wav_file, sr = librosa.load(
                    join(path, filename),
                    sr=22050
                )

                generate_stacked_image(
                    wav_file,
                    sr,
                    output_name
                )