"""
training.py — LSTM Model Construction and Training
====================================================
Author:  Chua Guang Yi
Project: Ludwig S.T. Meinung

Overview
--------
This module builds and trains the LSTM neural network that learns the
statistical patterns of the grammar strings produced by musicology.py.

The model treats music generation as a *sequence prediction* problem,
analogous to character-level text generation:
  - Input  : a window of ``bars`` consecutive grammar tokens (the "sentence")
  - Output : the single grammar token most likely to follow that window

Architecture
------------
Three stacked LSTM layers (128 units each) capture short- and medium-range
dependencies in the token sequence.  A Dropout layer (rate 0.2) discourages
overfitting by randomly zeroing activations during training.  A Dense + Softmax
output layer converts the LSTM's hidden state into a probability distribution
over the entire vocabulary.

    Input shape: (batch, bars, N_values)
      ↓
    LSTM(128, return_sequences=True)   — processes every time-step, passes
                                         hidden state to next LSTM layer
      ↓
    LSTM(128, return_sequences=True)   — same
      ↓
    LSTM(128, return_sequences=False)  — final time-step only; output fed to
                                         Dense layer
      ↓
    Dropout(0.2)
      ↓
    Dense(N_values) + Softmax          — probability over vocabulary

Training objective
------------------
Categorical cross-entropy measures how far the model's predicted distribution
is from the one-hot target.  RMSprop (with its adaptive per-parameter learning
rate) converges reliably on recurrent architectures.

Encoding: one-hot matrices
--------------------------
Both X (input) and y (target) are boolean one-hot matrices:

    X[i, t, k] = True   if the t-th token of the i-th sentence is vocabulary
                         element k, False otherwise.
    y[i, k]    = True   if the (bars+1)-th token of the i-th sentence
                         (the prediction target) is vocabulary element k.

Each "sentence" is a sliding window of ``bars`` consecutive tokens extracted
from the flat corpus with stride ``step=3``.

Public API
----------
build_model(corpus, val_indices, bars, epochs=700)
    Build, train, save, and return the Keras Sequential model.
"""

import logging

import numpy as np
from tensorflow.keras.layers import Activation, Dense, Dropout, LSTM
from tensorflow.keras.models import Sequential

logger = logging.getLogger(__name__)


def build_model(corpus, val_indices, bars, epochs=700):
    """Build and train a 3-layer LSTM on the grammar token corpus.

    Parameters
    ----------
    corpus : list[str]
        The flat list of all grammar tokens from all training pieces,
        as returned by extract.get_corpus_data().
    val_indices : dict[str, int]
        Mapping from grammar token string to integer index.  Used to
        construct the one-hot input and target matrices.
    bars : int
        Length of the look-back window (number of tokens) fed to the LSTM
        as a single training example.  Must match the value used in
        main.__generate_rules() at inference time.
    epochs : int, optional
        Number of full passes through the training data.  Default 700.
        Increase for longer/more complex corpora; decrease for quick tests.

    Returns
    -------
    tensorflow.keras.Model
        The trained model, also saved to ``model_music_gen.h5`` on disk.

    Side-effects
    ------------
    Writes ``model_music_gen.h5`` in the current working directory.
    If a file with that name already exists it will be overwritten.

    Notes
    -----
    Training time scales with ``len(corpus)``, ``N_values`` (vocabulary size),
    ``bars``, and ``epochs``.  On a CPU this can range from a few seconds to
    several minutes per epoch for typical Beethoven-sonata datasets.  A
    CUDA-enabled GPU will provide a significant speedup.
    """
    # Number of unique grammar tokens — determines the one-hot vector width
    # and the size of the output Dense layer.
    N_values = len(set(corpus))

    # --- Build training examples (sliding window) ----------------------------
    # step=3: advance the window by 3 tokens each time.  A smaller step
    # produces more training samples (at the cost of greater redundancy and
    # longer setup time); a larger step produces fewer but more diverse pairs.
    step = 3
    sentences   = []  # each entry: a list of `bars` consecutive tokens
    next_values = []  # each entry: the token immediately after the window

    for i in range(0, len(corpus) - bars, step):
        sentences.append(corpus[i: i + bars])
        next_values.append(corpus[i + bars])

    logger.info('nb sequences: %d', len(sentences))

    # --- One-hot encode into boolean matrices --------------------------------
    # X shape: (num_sentences, bars, N_values)
    # y shape: (num_sentences, N_values)
    # Using dtype=bool halves memory compared to float32 for sparse one-hot data.
    X = np.zeros((len(sentences), bars, N_values), dtype=bool)
    y = np.zeros((len(sentences), N_values), dtype=bool)

    for i, sentence in enumerate(sentences):
        for t, val in enumerate(sentence):
            # Mark the position corresponding to token `val` in time-step `t`.
            X[i, t, val_indices[val]] = 1
        # Mark the target token for this sentence.
        y[i, val_indices[next_values[i]]] = 1

    # --- Define model architecture -------------------------------------------
    model = Sequential()

    # Layer 1: LSTM with return_sequences=True passes its output at every
    # time-step to the next LSTM layer, preserving the full sequence.
    model.add(LSTM(128, return_sequences=True, input_shape=(bars, N_values)))

    # Layer 2: Another LSTM that continues processing the full sequence.
    model.add(LSTM(128, return_sequences=True))

    # Layer 3: Final LSTM; return_sequences=False means only the last
    # time-step's hidden state is forwarded — a fixed-size summary of the
    # entire input window.
    model.add(LSTM(128, return_sequences=False))

    # Dropout regularisation: randomly zero 20 % of units during training to
    # reduce co-adaptation and improve generalisation.
    model.add(Dropout(0.2))

    # Fully-connected output layer: one logit per vocabulary token.
    model.add(Dense(N_values))

    # Softmax converts logits to a proper probability distribution over tokens.
    # During inference, __sample() in main.py draws from this distribution.
    model.add(Activation('softmax'))

    # --- Compile -------------------------------------------------------------
    # categorical_crossentropy is the standard loss for single-label
    # classification over a vocabulary.
    # rmsprop: adaptive learning-rate optimiser that works well for RNNs.
    model.compile(loss='categorical_crossentropy', optimizer='rmsprop')

    # --- Train ---------------------------------------------------------------
    # batch_size=128: process 128 sentences per gradient update.  Larger
    # batches are faster per epoch but may require learning-rate tuning.
    model.fit(X, y, batch_size=128, epochs=epochs)

    # Persist the trained weights so the model can be reloaded later without
    # retraining.  Rename this path if you want to keep multiple checkpoints.
    model.save('model_music_gen.h5')
    logger.info("Model saved to model_music_gen.h5")

    return model
