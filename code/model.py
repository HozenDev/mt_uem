from keras import Model
from keras.models import Sequential
from keras.layers import Dense, InputLayer, Dropout, Input, Embedding, Concatenate, LayerNormalization, Activation, Lambda
from keras.optimizers import Adam, AdamW
from keras.regularizers import l2

import tensorflow as tf

def make_weighted_quantile_loss(q=(0.5,0.8,0.95), w=(0.5,0.3,0.2), width_penalty=0.0):
    q = tf.constant(q, tf.float32); w = tf.constant(w, tf.float32)
    def loss(y_true, y_pred):  # y_pred in LOG space
        y_true = tf.reshape(tf.cast(y_true, tf.float32), (-1,1))
        e = y_true - y_pred
        pin = tf.maximum(q*e, (q-1.)*e)
        pin = tf.reduce_mean(tf.reduce_sum(w*pin, axis=1))
        if width_penalty>0:
            pin += width_penalty * tf.reduce_mean(tf.nn.relu(y_pred[:,2]-y_pred[:,0]))
        return pin
    return loss

def _make_quantile_loss(quantiles=(0.5, 0.8, 0.95)):
    q = tf.constant(quantiles, dtype=tf.float32)
    def quantile_loss(y_true, y_pred):
        # y_true: [B], y_pred: [B, Q]
        e = tf.expand_dims(y_true, -1) - y_pred
        return tf.reduce_mean(tf.maximum(q * e, (q - 1.0) * e))
    return quantile_loss

def dnn_qlogits_with_embeddings(num_numeric:int,
                                cardinalities:list[int],
                                hidden:list[int],
                                n_output:int=3,
                                activation:str='elu',
                                activation_out:str='linear',
                                dropout:float=0.0,
                                dropout_input:float=0.0,
                                kernel_regularizer:float=0.0,
                                kernel_regularizer_L1:float=0.0,
                                metrics=['mse'],
                                lrate:float=0.001,
                                name:str="dnn_qlogits_emb"):
    """
    Multi-input Keras 3 model:
      - one numeric input of shape (num_numeric,)
      - one int32 input per categorical feature (len(cardinalities))
      - n_output=3 -> [P50,P80,P95] on log(runtime) with pinball loss
    """
    reg = None
    if kernel_regularizer is not None and kernel_regularizer > 0.0:
        reg = l2(kernel_regularizer)

    # inputs
    inp_num = Input(shape=(num_numeric,), name="num")
    inp_cats = [Input(shape=(), dtype="int32", name=f"cat_{i}")
                for i in range(len(cardinalities))]

    # embeddings
    def emb_dim(card):  # small, regularized dims
        return min(32, max(8, int(round(card**0.25 * 8))))
    embs = [
        Embedding(input_dim=card, output_dim=emb_dim(card), name=f"emb_{i}")(inp_cats[i])
        for i, card in enumerate(cardinalities)
    ]

    x = Concatenate(name="concat_inputs")([inp_num] + embs)

    if dropout_input and dropout_input > 0.0:
        x = Dropout(dropout_input, name="drop_in")(x)

    # hidden stack
    for i, h in enumerate(hidden):
        x = Dense(h, activation=activation, kernel_regularizer=reg, name=f"hidden{i}")(x)
        if dropout and dropout > 0.0:
            x = Dropout(dropout, name=f"drop{i}")(x)

    out = Dense(n_output, activation=activation_out, name="output")(x)

    model = Model(inputs=[inp_num] + inp_cats, outputs=out, name=name)

    loss = _make_quantile_loss((0.5, 0.8, 0.95)) if n_output == 3 else "mse"
    # loss = make_weighted_quantile_loss(q=(0.5,0.8,0.95), w=(1e-4, 3e-4, 1e-3), width_penalty=1.0)
    opt = Adam(learning_rate=lrate)
    model.compile(loss=loss, optimizer=opt, metrics=metrics)
    return model

# Define an improved deep_network_basic function
def dnn_basic(n_inputs:int,
              n_hidden:list,
              n_output:int,
              activation:str='elu',
              activation_out:str='linear',
              dropout:float=0.0,
              dropout_input:float=0.0,
              kernel_regularizer:float=0.0,
              kernel_regularizer_L1:float=0.0,
              metrics=['mse'],
              lrate:float=0.001) -> Sequential:
    """
    Constructs a sequential neural network model.

    :param n_inputs: Number of input features.
    :param n_hidden: List containing the number of neurons for each hidden layer.
    :param n_output: Number of output neurons.
    :param activation: Activation function for the hidden layers.
    :param activation_out: Activation function for the output layer.
    :param dropout: Dropout rate for hidden layers.
    :param dropout_input: Dropout rate for input layer.
    :param kernel_regularizer: L2 regularization parameter.
    :param kernel_regularizer_L1: L1 regularization parameter.
    :param metrics: List of metrics to track during training.
    :param lrate: Learning rate for the optimizer.
    :return: Compiled Keras sequential model.
    """
    model = Sequential()
    model.add(InputLayer(shape=(n_inputs,)))

    # Dropout on INPUT layer
    if dropout_input is not None and dropout_input > 0.0:
        model.add(Dropout(dropout_input))

    # Hidden layer management
    for i, n in enumerate(n_hidden):

        if kernel_regularizer is not None and kernel_regularizer > 0.0:
            model.add(Dense(n, activation=activation, name=f'hidden{i}', 
                            kernel_regularizer=l2(kernel_regularizer)))
        else:
            model.add(Dense(n, activation=activation, name=f'hidden{i}'))

        if dropout is not None and dropout > 0.0:
            model.add(Dropout(dropout))


    # Output layer
    model.add(Dense(n_output, activation=activation_out, name='output'))

    # Compile the model
    opt = Adam(learning_rate=lrate)
    model.compile(loss='mse', optimizer=opt, metrics=metrics)
    
    return model

def quantile_huber_loss(taus=(0.5, 0.8, 0.95), delta=0.1, weights=(1.0, 1.2, 1.5), noncross_penalty=0.0):
    """
    Smooth quantile (tilted-Huber) loss.
    - u = y_true - y_pred
    - For u>=0 use tau; for u<0 use (1 - tau).
    This keeps the loss non-negative.
    """
    import tensorflow as tf
    taus = tf.constant(taus, dtype=tf.float32)
    weights = tf.constant(weights, dtype=tf.float32)

    def huber_abs(u, delta):
        # symmetric, always non-negative
        abs_u = tf.abs(u)
        return tf.where(abs_u <= delta,
                        0.5 * tf.square(abs_u) / delta,
                        abs_u - 0.5 * delta)

    def side_weighted(u, tau, delta):
        h = huber_abs(u, delta)             # ≥ 0
        return tf.where(u >= 0.0, tau * h, (1.0 - tau) * h)

    def loss_fn(y_true, y_pred):
        q50, q80, q95 = tf.unstack(y_pred, axis=-1)
        u50 = y_true - q50
        u80 = y_true - q80
        u95 = y_true - q95

        L50 = side_weighted(u50, taus[0], delta)
        L80 = side_weighted(u80, taus[1], delta)
        L95 = side_weighted(u95, taus[2], delta)

        base = (weights[0]*L50 + weights[1]*L80 + weights[2]*L95)
        base = tf.reduce_mean(base)

        if noncross_penalty and noncross_penalty > 0.0:
            p1 = tf.reduce_mean(tf.nn.relu(q50 - q80))
            p2 = tf.reduce_mean(tf.nn.relu(q80 - q95))
            base += noncross_penalty * (p1 + p2)
        return base

    return loss_fn


def _emb_dim(card):
    return min(32, max(8, int(round(card**0.25 * 8))))

def _res_block(x, width, dropout=0.1, act="gelu", reg=None, name="rb"):
    h = LayerNormalization(name=f"{name}_ln")(x)
    h = Dense(width, activation=act, kernel_regularizer=reg, name=f"{name}_fc1")(h)
    if dropout and dropout > 0.0:
        h = Dropout(dropout, name=f"{name}_drop")(h)
    h = Dense(x.shape[-1], activation=None, kernel_regularizer=reg, name=f"{name}_fc2")(h)
    return Activation("linear", name=f"{name}_skip")(x + h)

def dnn_qmonotone_with_embeddings(num_numeric:int,
                                  cardinalities:list[int],
                                  hidden:list[int]=[256,128,64],
                                  n_output:int=3,
                                  activation:str='gelu',
                                  dropout:float=0.1,
                                  dropout_input:float=0.0,
                                  kernel_regularizer:float=1e-4,
                                  emb_l2:float=0.0,
                                  lrate:float=5e-4,
                                  weight_decay:float=1e-4,
                                  tau_weights=(1.0,1.2,1.5),
                                  huber_delta:float=0.1,
                                  noncross_penalty:float=0.0,
                                  name:str="dnn_qmonotone_emb"):
    """
    Multi-input Keras 3 model:
      - numeric input: (num_numeric,)
      - one int32 input per categorical feature
      - outputs [q50, q80, q95] on log(runtime) with *monotone* construction
    """

    reg = l2(kernel_regularizer) if (kernel_regularizer and kernel_regularizer > 0.0) else None

    # Inputs
    inp_num = Input(shape=(num_numeric,), name="num")
    inp_cats = [Input(shape=(), dtype="int32", name=f"cat_{i}") for i in range(len(cardinalities))]

    # Embeddings
    embs = []
    for i, card in enumerate(cardinalities):
        e = Embedding(input_dim=card, output_dim=_emb_dim(card),
                      embeddings_regularizer=l2(emb_l2) if emb_l2>0 else None,
                      name=f"emb_{i}")(inp_cats[i])
        embs.append(e)

    x = Concatenate(name="concat_inputs")([inp_num] + embs)
    if dropout_input and dropout_input > 0.0:
        x = Dropout(dropout_input, name="drop_in")(x)

    # Trunk: dense + a couple of residual blocks
    # First projection to a stable width
    width = hidden[0] if isinstance(hidden, (list, tuple)) and len(hidden)>0 else 256
    x = Dense(width, activation=activation, kernel_regularizer=reg, name="proj")(x)

    # Residual blocks (width preserved by design)
    x = _res_block(x, width=hidden[1] if len(hidden)>1 else width, dropout=dropout, act=activation, reg=reg, name="rb1")
    x = _res_block(x, width=hidden[2] if len(hidden)>2 else width, dropout=dropout, act=activation, reg=reg, name="rb2")

    # Raw outputs: q50_raw, d80_raw, d95_raw
    raw = Dense(3, activation="linear", kernel_regularizer=reg, name="raw_head")(x)

    # Monotone transform to [q50, q80, q95]
    def _to_monotone(t):
        q50_raw = t[..., 0:1]
        d80_raw = t[..., 1:2]
        d95_raw = t[..., 2:3]
        q50 = q50_raw
        q80 = q50 + tf.nn.softplus(d80_raw)
        q95 = q80 + tf.nn.softplus(d95_raw)
        return tf.concat([q50, q80, q95], axis=-1)

    out = Lambda(_to_monotone, name="monotone_quantiles")(raw)

    model = Model(inputs=[inp_num] + inp_cats, outputs=out, name=name)

    loss = quantile_huber_loss(taus=(0.5,0.8,0.95),
                               delta=huber_delta,
                               weights=tau_weights,
                               noncross_penalty=noncross_penalty)

    optimizer = AdamW(learning_rate=lrate, weight_decay=weight_decay)
    model.compile(optimizer=optimizer, loss=loss)
    return model
