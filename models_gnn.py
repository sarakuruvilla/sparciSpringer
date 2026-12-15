"""
PM2.5-GNN (Wang et al. 2020, SIGSPATIAL, doi:10.1145/3397536.3422208) re-implemented in Keras
for the station setting used in this study.

What is kept from the original (github.com/shuowang-ai/PM2.5-GNN, model/PM25_GNN.py):
  * directed graph over the target and its neighbours, static edge attributes (distance, bearing);
  * physics-guided edge weight  w_ij = ReLU(3 * ws_i * cos(|bearing_ij - wind_to_i|) / dist_ij),
    computed from the SOURCE node's own wind speed and direction;
  * edge MLP  [x_src, x_tgt, edge_attr_norm, w_ij] -> 32 -> 30 (sigmoid),
    node update = sum of incoming messages minus sum of outgoing messages, node MLP -> 13 (sigmoid);
  * GRU cell (64 units) shared by all nodes, input = [GNN output, node features].

What is adapted (stated in the manuscript):
  * The original rolls the GRU over the FORECAST steps using reanalysis meteorology at future
    times (information not available to the other models here). We roll it over the 24-h
    HISTORY window instead, using only observations up to t0, and read the target node's final
    hidden state through a dense layer to predict y(t0 + h). All models therefore see the same
    information set.
  * The graph is the target plus its five nearest stations, fully connected (30 directed edges),
    rather than the original city-level graph with distance/altitude thresholds.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers

import common

N_FEAT = 6          # pm, ws, sin(wd_from), cos(wd_from), sin(hour), cos(hour)  (standardised)


def build_graph_inputs(d):
    """Node histories aligned with common.build_dataset(d) samples.

    returns X_nodes (S, 24, N, 6) float32, X_wind (S, 24, N, 2) raw [ws m/s, wind-TO direction rad],
            edge_index (2, E), edge_attr (E, 2) [dist km, bearing rad]."""
    nodes = [d['local']] + list(d['neighbors'])
    t0s = d['t0']
    series = []
    for name in nodes:
        st = common.load_station(name)
        series.append(st)
    n = len(series[0])
    hour = series[0]['hour'].values
    F = np.zeros((n, len(nodes), N_FEAT), np.float32)
    W = np.zeros((n, len(nodes), 2), np.float32)
    for k, st in enumerate(series):
        wd_from = np.radians(st['wd'].values.astype(float))
        F[:, k, 0] = st['pm'].values
        F[:, k, 1] = st['ws'].values
        F[:, k, 2] = np.sin(wd_from)
        F[:, k, 3] = np.cos(wd_from)
        F[:, k, 4] = np.sin(2 * np.pi * hour / 24)
        F[:, k, 5] = np.cos(2 * np.pi * hour / 24)
        W[:, k, 0] = st['ws'].values
        W[:, k, 1] = (wd_from + np.pi) % (2 * np.pi)          # direction the wind blows TOWARDS
    win = common.WIN
    idx = t0s[:, None] + np.arange(-win + 1, 1)[None, :]       # (S, 24): hours t0-23 .. t0
    Xn, Xw = F[idx], W[idx]

    src, tgt, dist, bear = [], [], [], []
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            if i == j:
                continue
            la, lo = common.COORDS[a]; lb, lob = common.COORDS[b]
            src.append(i); tgt.append(j)
            dist.append(max(common.haversine_km(la, lo, lb, lob), 0.5))   # guard co-located sites
            bear.append(np.radians(common.bearing_deg(la, lo, lb, lob)))   # direction src -> tgt
    edge_index = np.array([src, tgt])
    edge_attr = np.stack([dist, bear], 1).astype(np.float32)
    return Xn, Xw, edge_index, edge_attr


def normalise_nodes(Xn, tr):
    m = Xn[tr].reshape(-1, N_FEAT).mean(0); s = Xn[tr].reshape(-1, N_FEAT).std(0) + 1e-8
    m[2:] = 0.0; s[2:] = 1.0                     # sin/cos channels are already bounded
    return ((Xn - m) / s).astype(np.float32)


class GraphGNN(layers.Layer):
    def __init__(self, edge_index, edge_attr, e_h=32, e_out=30, n_out=13, **kw):
        super().__init__(**kw)
        self.src = tf.constant(edge_index[0], tf.int32)
        self.tgt = tf.constant(edge_index[1], tf.int32)
        self.n_nodes = int(edge_index.max()) + 1
        ea = edge_attr.astype(np.float32)
        self.dist = tf.constant(ea[:, 0])
        self.bear = tf.constant(ea[:, 1])
        self.ea_norm = tf.constant((ea - ea.mean(0)) / (ea.std(0) + 1e-8))
        self.edge_mlp = tf.keras.Sequential([layers.Dense(e_h, activation='sigmoid'),
                                             layers.Dense(e_out, activation='sigmoid')])
        self.node_mlp = layers.Dense(n_out, activation='sigmoid')
        # incidence matrices: messages added at targets, subtracted at sources
        E = edge_index.shape[1]
        A_in = np.zeros((self.n_nodes, E), np.float32); A_in[edge_index[1], np.arange(E)] = 1
        A_out = np.zeros((self.n_nodes, E), np.float32); A_out[edge_index[0], np.arange(E)] = 1
        self.A = tf.constant(A_in - A_out)

    def call(self, x, wind):
        # x: (B, N, F) node features; wind: (B, N, 2) raw [ws, wind-to direction]
        xs = tf.gather(x, self.src, axis=1)                       # (B, E, F)
        xt = tf.gather(x, self.tgt, axis=1)
        ws = tf.gather(wind[..., 0], self.src, axis=1)            # (B, E)
        wdir = tf.gather(wind[..., 1], self.src, axis=1)
        theta = tf.abs(self.bear[None, :] - wdir)
        w = tf.nn.relu(3.0 * ws * tf.cos(theta) / self.dist[None, :])
        B = tf.shape(x)[0]
        ea = tf.tile(self.ea_norm[None], [B, 1, 1])
        msg = self.edge_mlp(tf.concat([xs, xt, ea, w[..., None]], -1))   # (B, E, 30)
        agg = tf.einsum('ne,bec->bnc', self.A, msg)                        # in-flow minus out-flow
        return self.node_mlp(agg)                                          # (B, N, 13)


class PM25GNN(Model):
    def __init__(self, edge_index, edge_attr, hid=64, **kw):
        super().__init__(**kw)
        self.gnn = GraphGNN(edge_index, edge_attr)
        self.cell = layers.GRUCell(hid)
        self.hid = hid
        self.out_layer = layers.Dense(1)

    def call(self, inputs):
        xn, xw = inputs                        # (B, T, N, F), (B, T, N, 2)
        B = tf.shape(xn)[0]; N = xn.shape[2]; T = xn.shape[1]
        h = tf.zeros([B * N, self.hid])
        for t in range(T):
            x = xn[:, t]
            g = self.gnn(x, xw[:, t])
            z = tf.reshape(tf.concat([g, x], -1), [B * N, -1])
            h, _ = self.cell(z, [h])
        h = tf.reshape(h, [B, N, self.hid])
        return self.out_layer(h[:, 0])         # node 0 = target station


def make_builder(edge_index, edge_attr):
    def build(seed):
        np.random.seed(seed); tf.random.set_seed(seed)
        m = PM25GNN(edge_index, edge_attr)
        m.compile(optimizer=optimizers.Adam(0.001), loss='mse')
        return m
    return build
