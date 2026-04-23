"""Author: Philipp Gross
https://github.com/phipleg/keras/blob/crf/keras/layers/crf.py
"""
try:
    from keras import backend as K
    from keras import constraints, initializers, regularizers
    from keras.engine import InputSpec, Layer
except ImportError:
    print(
        "Problem occured while trying to import keras. If the "
        "library is not installed visit https://keras.io/ "
        "for more details."
    )
    raise


def path_energy(y, x, U, b_start=None, b_end=None, mask=None):
    """
    Calculates the energy of a tag path y for a given input x (with mask),
    transition energies U and boundary energies b_start, b_end.
    """
    pass


def path_energy0(y, x, U, mask=None):
    """
    Path energy without boundary potential handling.
    """
    pass


def sparse_chain_crf_loss(y, x, U, b_start=None, b_end=None, mask=None):
    """
    Given the true sparsely encoded tag sequence y, input x (with mask),
    transition energies U, boundary energies b_start and b_end, it computes the
    loss function of a Linear Chain Conditional Random Field:

    loss(y, x) = NNL(P(y|x)), where P(y|x) = exp(E(y, x)) / Z.
    So, loss(y, x) = - E(y, x) + log(Z)

    Here, E(y, x) is the tag path energy, and Z is the normalization constant.
    The values log(Z) is also called free energy.
    """
    pass


def chain_crf_loss(y, x, U, b_start=None, b_end=None, mask=None):
    """
    Variant of sparse_chain_crf_loss but with one-hot encoded tags y.
    """
    pass


def add_boundary_energy(x, b_start=None, b_end=None, mask=None):
    """
    Given the observations x, it adds the start boundary energy b_start (resp.

    end boundary energy b_end on the start (resp. end) elements and multiplies
    the mask.
    """
    pass


def viterbi_decode(x, U, b_start=None, b_end=None, mask=None):
    """
    Computes the best tag sequence y for a given input x, i.e. the one that
    maximizes the value of path_energy.
    """
    pass


def free_energy(x, U, b_start=None, b_end=None, mask=None):
    """
    Computes efficiently the sum of all path energies for input x, when runs
    over all possible tag sequences.
    """
    pass


def free_energy0(x, U, mask=None):
    """
    Free energy without boundary potential handling.
    """
    pass


def _forward(x, reduce_step, initial_states, U, mask=None):
    """
    Forward recurrence of the linear chain crf.
    """
    pass


def batch_gather(reference, indices):
    pass


def _backward(gamma, mask):
    """
    Backward recurrence of the linear chain crf.
    """
    pass


class ChainCRF(Layer):
    """
    A Linear Chain Conditional Random Field output layer.

    It carries the loss function and its weights for computing
    the global tag sequence scores. While training it acts as
    the identity function that passes the inputs to the subsequently
    used loss function. While testing it applies Viterbi decoding
    and returns the best scoring tag sequence as one-hot encoded vectors.

    # Arguments
        init: weight initialization function for chain energies U.
            Can be the name of an existing function (str),
            or a Theano function (see: [initializers](../initializers.md)).
        U_regularizer: instance of [WeightRegularizer](../regularizers.md)
            (eg. L1 or L2 regularization), applied to the transition
            weight matrix.
        b_start_regularizer: instance of [WeightRegularizer](../regularizers.md)
            applied to the start bias b.
        b_end_regularizer: instance of [WeightRegularizer](../regularizers.md)
            module, applied to the end bias b.
        b_start_constraint: instance of the [constraints](../constraints.md)
            module, applied to the start bias b.
        b_end_constraint: instance of the [constraints](../constraints.md)
            module, applied to the end bias b.
        weights: list of Numpy arrays for initializing [U, b_start, b_end].
            Thus it should be a list of 3 elements of shape
            [(n_classes, n_classes), (n_classes, ), (n_classes, )]

    # Input shape
        3D tensor with shape `(nb_samples, timesteps, nb_classes)`, where
        `timesteps >= 2`and `nb_classes >= 2`.

    # Output shape
        Same shape as input.

    # Masking
        This layer supports masking for input sequences of variable length.

    Examples
    --------

    .. code-block:: python

        # As the last layer of sequential layer with
        # model.output_shape == (None, timesteps, nb_classes)
        crf = ChainCRF()
        model.add(crf)
        # now: model.output_shape == (None, timesteps, nb_classes)
        # Compile model with chain crf loss (and one-hot encoded labels) and accuracy
        model.compile(loss=crf.loss, optimizer='sgd', metrics=['accuracy'])
        # Alternatively, compile model with sparsely encoded labels and sparse accuracy:
        model.compile(loss=crf.sparse_loss, optimizer='sgd',
            metrics=['sparse_categorical_accuracy'])


    Notes
    -----

    ## Model loading

    When you want to load a saved model that has a crf output, then loading
    the model with ``keras.models.load_model`` won't work properly because
    the reference of the loss function to the transition parameters is lost. To
    fix this, you need to use the parameter ``custom_objects`` as follows:

    .. code-block:: python

        from keras.layer.crf import create_custom_objects:
        model = keras.models.load_model(
            filename,
            custom_objects=create_custom_objects()
        )

    ## Temporal sample weights

    Given a ChainCRF instance crf both loss functions, crf.loss and
    crf.sparse_loss, return a tensor of shape (batch_size, 1) and not
    (batch_size, maxlen). that sample weighting in temporal mode.
    """

    def __init__(
        self,
        init="glorot_uniform",
        U_regularizer=None,
        b_start_regularizer=None,
        b_end_regularizer=None,
        U_constraint=None,
        b_start_constraint=None,
        b_end_constraint=None,
        weights=None,
        **kwargs,
    ):
        super(ChainCRF, self).__init__(**kwargs)
        self.init = initializers.get(init)
        self.U_regularizer = regularizers.get(U_regularizer)
        self.b_start_regularizer = regularizers.get(b_start_regularizer)
        self.b_end_regularizer = regularizers.get(b_end_regularizer)
        self.U_constraint = constraints.get(U_constraint)
        self.b_start_constraint = constraints.get(b_start_constraint)
        self.b_end_constraint = constraints.get(b_end_constraint)

        self.initial_weights = weights

        self.supports_masking = True
        self.uses_learning_phase = True
        self.input_spec = [InputSpec(ndim=3)]

    def compute_output_shape(self, input_shape):
        pass

    def compute_mask(self, input, mask=None):
        pass

    def _fetch_mask(self):
        pass

    def build(self, input_shape):
        pass

    def call(self, x, mask=None):
        """
        Call method.
        """
        pass

    def loss(self, y_true, y_pred):
        """
        Linear Chain Conditional Random Field loss function.
        """
        pass

    def sparse_loss(self, y_true, y_pred):
        """
        Linear Chain Conditional Random Field loss function with sparse tag
        sequences.
        """
        pass

    def get_config(self):
        pass


def create_custom_objects():
    """
    Returns the custom objects, needed for loading a persisted model.
    """
    instanceHolder = {"instance": None}

    class ChainCRFClassWrapper(ChainCRF):
        def __init__(self, *args, **kwargs):
            instanceHolder["instance"] = self
            super(ChainCRFClassWrapper, self).__init__(*args, **kwargs)

    def loss(*args):
        pass

    def sparse_loss(*args):
        pass

    return {
        "ChainCRF": ChainCRFClassWrapper,
        "ChainCRFClassWrapper": ChainCRFClassWrapper,
        "loss": loss,
        "sparse_loss": sparse_loss,
    }
