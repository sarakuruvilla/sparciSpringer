"""
Control models for the revision (same CNN-BiGRU backbone as the spatial-attention network).

  cnn_local     CNN-BiGRU on the local window only, no neighbour input.
                Separates the effect of the larger backbone from the effect of neighbour data
                (the single-node GRU baseline is a smaller network).
  spatial_mean  CNN-BiGRU + neighbours averaged with EQUAL weights (no wind/distance gating).
                Separates the effect of wind-conditioned attention from simply adding
                neighbour readings.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers


def _seed(seed):
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _backbone(inp_local):
    x = layers.Conv1D(32, 3, padding='same', activation='relu')(inp_local)
    x = layers.Conv1D(32, 3, padding='same', activation='relu')(x)
    x = layers.Conv1D(32, 3, padding='same', activation='relu')(x)
    return layers.Dropout(0.3)(x)


def _head(x):
    y = layers.Bidirectional(layers.GRU(16, return_sequences=True))(x)
    y = layers.Bidirectional(layers.GRU(16))(y)
    return layers.Dense(1)(y)


def build_cnn_local(seed):
    _seed(seed)
    inp_local = layers.Input(shape=(24, 4))
    out = _head(_backbone(inp_local))
    m = Model(inp_local, out)
    m.compile(optimizer=optimizers.Adam(0.001), loss='mse')
    return m


class MeanNeighbours(layers.Layer):
    def call(self, xN):                      # (batch, K, 5) -> (batch, 5)
        return tf.reduce_mean(xN, axis=1)


def build_spatial_mean(seed):
    _seed(seed)
    inp_local = layers.Input(shape=(24, 4))
    inp_neigh = layers.Input(shape=(5, 5))
    x = _backbone(inp_local)
    ctx = layers.RepeatVector(24)(MeanNeighbours()(inp_neigh))
    out = _head(layers.Concatenate(axis=-1)([x, ctx]))
    m = Model([inp_local, inp_neigh], out)
    m.compile(optimizer=optimizers.Adam(0.001), loss='mse')
    return m
