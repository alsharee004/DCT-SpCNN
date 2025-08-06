import numpy as np
import tensorflow.compat.v1 as tf
from tensorflow.keras.datasets import mnist
from sklearn.metrics import precision_score, recall_score, f1_score, cohen_kappa_score, confusion_matrix
import time

tf.disable_v2_behavior()
tf.compat.v1.disable_resource_variables()

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()
import numpy as np
import tensorflow.compat.v1 as tf
from tensorflow.keras.datasets import mnist
from sklearn.metrics import precision_score, recall_score, f1_score, cohen_kappa_score, confusion_matrix
import time

tf.disable_v2_behavior()
tf.compat.v1.disable_resource_variables()

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Preprocess the data
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
y_train_original = y_train.copy()  # Keep original labels for metrics
y_test_original = y_test.copy()    # Keep original labels for metrics
y_train = tf.keras.utils.to_categorical(y_train, 10)
y_test = tf.keras.utils.to_categorical(y_test, 10)

# Set the parameters
NumIteration = 2001 # Increased for better training
EvalFreq = 2000
BatchLength = 64
Size = [28, 28, 1]
input_size = [28, 28]
num_channels = 1
LearningRate = 1e-4
num_kernels = [1, 4, 16]  # Modified for better performance
NumClasses = 10
kernel_size = [5, 5]
stride = [2, 2]

# Memory access tracking
memory_accesses = {'read_accesses': 0, 'write_accesses': 0}

def track_memory_access(tensor_shape, access_type='read'):
    global memory_accesses
    if access_type == 'read':
        memory_accesses['read_accesses'] += 1
    else:
        memory_accesses['write_accesses'] += 1

# DCT functions
def dct_2d(x):
    """2D DCT implementation using sequential 1D DCTs"""
    input_shape = x.get_shape().as_list()
    track_memory_access(input_shape, 'read')
    
    # x shape: [channels, batch, height, width]
    # First transpose to put height on last axis: [channels, batch, width, height]
    x_transposed = tf.transpose(x, [0, 1, 3, 2])
    track_memory_access(input_shape, 'write')
    
    # Apply DCT along height (now last axis)
    x_dct_h = tf.spectral.dct(x_transposed, type=2, norm='ortho')
    track_memory_access(input_shape, 'write')
    
    # Transpose back to put width on last axis: [channels, batch, height, width]
    x_back = tf.transpose(x_dct_h, [0, 1, 3, 2])
    track_memory_access(input_shape, 'write')
    
    # Apply DCT along width (last axis)
    x_dct_hw = tf.spectral.dct(x_back, type=2, norm='ortho')
    track_memory_access(input_shape, 'write')
    
    return x_dct_hw

def dct_relu(x, threshold=0.1):
    
    magnitude_squared = x * x
    mask = tf.cast(magnitude_squared > threshold, tf.float32)
   
    """ReLU activation adapted for DCT domain"""
    shape = x.get_shape().as_list()
    track_memory_access(shape, 'read')
    track_memory_access(shape, 'write')
    # Apply ReLU with a threshold to maintain DCT properties
    return mask * x 

def convolution_in_dct_domain(dct_input, out_channels, layer_idx):
    """VGG-style convolution operation in DCT domain"""
    in_shape = dct_input.get_shape().as_list()
    track_memory_access(in_shape, 'read')
    
    batch_size = tf.shape(dct_input)[0]
    
    # Bias parameters (real-valued for DCT)
    bias = tf.get_variable('Bias', [out_channels], dtype=tf.float32)
    track_memory_access([out_channels], 'read')
    
    # VGG-style spectral pooling - more aggressive pooling for deeper layers
    if layer_idx < 2:  # First two layers keep more frequencies
        keep_ratio = 0.85
    else:  # Later layers can afford more aggressive pooling
        keep_ratio = 0.75
        
    keep_h = int(in_shape[1] * keep_ratio)
    keep_w = int(in_shape[2] * keep_ratio)
    dct_input = tf.slice(dct_input, [0, 0, 0, 0],
                       [-1, keep_h, keep_w, in_shape[-1]])
    
    pooled_shape = [in_shape[0], keep_h, keep_w, in_shape[-1]]
    track_memory_access(pooled_shape, 'write')
    
    # Update shape after pooling
    pooled_shape = dct_input.get_shape().as_list()
    
    # Weight parameters (real-valued for DCT)
    w = tf.get_variable('weights', [pooled_shape[1], pooled_shape[2], 
                                   pooled_shape[3], out_channels])
    weight_shape = [pooled_shape[1], pooled_shape[2], pooled_shape[3], out_channels]
    track_memory_access(weight_shape, 'read')
    
    # Element-wise multiplication in DCT domain
    out = []
    for ind in range(out_channels):
        weight_channel = w[:, :, :, ind]  # Shape: [H, W, in_channels]
        track_memory_access([pooled_shape[1], pooled_shape[2], pooled_shape[3]], 'read')
        
        # Multiply input with weight and sum over input channels
        res = tf.multiply(dct_input, tf.expand_dims(weight_channel, 0))  # Broadcasting
        track_memory_access(pooled_shape, 'read')
        track_memory_access(pooled_shape, 'write')
        
        res = tf.reduce_sum(res, axis=3, keepdims=True)  # Sum over input channels
        track_memory_access([pooled_shape[0], pooled_shape[1], pooled_shape[2], 1], 'write')
        
        res = tf.add(res, bias[ind])  # Add bias
        track_memory_access([1], 'read')
        track_memory_access([pooled_shape[0], pooled_shape[1], pooled_shape[2], 1], 'write')
        
        out.append(res)
    
    out = tf.concat(out, axis=3)  # Concatenate along channel dimension
    output_shape = [pooled_shape[0], pooled_shape[1], pooled_shape[2], out_channels]
    track_memory_access(output_shape, 'write')
    
    # Batch normalization
    out = tf.layers.batch_normalization(out, training=True)
    track_memory_access(output_shape, 'read')
    track_memory_access(output_shape, 'write')
    
    # Apply DCT-adapted activation
    return dct_relu(out)

# Updated memory access calculation function
def compute_dct_memory_access(input_size, num_channels, num_kernels, kernel_size, stride):
    """
    Updated memory access calculation for DCT domain CNN
    """
    total_memory_access = 0
    current_size = input_size[:]
    current_channels = num_channels
    
    for i in range(len(num_kernels)):
        output_height = (current_size[0] - kernel_size[0] + 1) // stride[0]
        output_width = (current_size[1] - kernel_size[1] + 1) // stride[1]
        
        # Memory access for input data
        input_memory_access = current_size[0] * current_size[1] * current_channels
        total_memory_access += input_memory_access
        
        # Memory access for DCT coefficients
        dct_coeff_access = (current_size[0] + current_size[1]) * current_channels
        total_memory_access += dct_coeff_access
        
        # Memory access for output activations
        output_memory_access = output_height * output_width * num_kernels[i]
        total_memory_access += output_memory_access
        
        current_size = [output_height, output_width]
        current_channels = num_kernels[i]
    
    # Memory access for fully connected layer
    fc_input_size = current_size[0] * current_size[1] * current_channels
    fc_output_size = NumClasses
    fc_memory_access = fc_input_size * fc_output_size
    total_memory_access += fc_memory_access
    
    return total_memory_access

# Updated FLOPS calculation function
def compute_dct_domain_flops(input_size, num_channels, num_kernels, kernel_size, stride):
    total_flops = 0
    
    # Iterate through each convolutional layer
    for i in range(len(num_kernels)):
        output_height = (input_size[0] - kernel_size[0] + 1) // stride[0]
        output_width = (input_size[1] - kernel_size[1] + 1) // stride[1]
        
        # Estimate FLOPs for DCT transformation (fewer operations than FFT)
        flops_dct_input = 3 * input_size[0] * input_size[1] * num_channels
        flops_dct_kernel = 3 * kernel_size[0] * kernel_size[1] * num_channels * num_kernels[i]
        
        total_flops += (flops_dct_input + flops_dct_kernel)
        input_size = (output_height, output_width)
    
    # Fully connected layer FLOPs
    fc_input_size = input_size[0] * input_size[1] * num_kernels[-1]
    fc_output_size = NumClasses
    flops_fc = 2 * fc_input_size * fc_output_size
    total_flops += flops_fc
    
    return total_flops

# Build the DCT-LeNet model
# Reset graph and create placeholders
tf.reset_default_graph()
InputData = tf.placeholder(tf.float32, [None] + Size)
OneHotLabels = tf.placeholder(tf.float32, [None, NumClasses])
is_training = tf.placeholder(tf.bool, name='is_training')

# Transform input to DCT domain
CurrentInput = InputData
# Transpose to apply DCT on spatial dimensions
CurrentInput = tf.transpose(CurrentInput, [3, 0, 1, 2])
# Apply 2D DCT
dctInput = dct_2d(CurrentInput)
# Transpose back to [batch, height, width, channels]
dctInput = tf.transpose(dctInput, [1, 2, 3, 0])

# Create convolutional layers in DCT domain
for N in range(len(num_kernels)):
    with tf.variable_scope('conv' + str(N)):
        dctInput = convolution_in_dct_domain(dctInput, num_kernels[N], N)

# Dynamic batch size handling for flattening
with tf.variable_scope('Flatten'):
    batch_size = tf.shape(dctInput)[0]
    flattened = tf.reshape(dctInput, [batch_size, -1])
    FeatureLength = int(np.prod(dctInput.get_shape().as_list()[1:]))
    track_memory_access([BatchLength, FeatureLength], 'read')
    track_memory_access([BatchLength, FeatureLength], 'write')

# Create fully connected layers
with tf.variable_scope('FC1'):
    W1 = tf.get_variable('W1', [FeatureLength, 120])
    B1 = tf.get_variable('B1', [120])
    FC1 = tf.nn.relu(tf.matmul(flattened, W1) + B1)
    track_memory_access([FeatureLength, 120], 'read')
    track_memory_access([BatchLength, FeatureLength], 'read')
    track_memory_access([BatchLength, 120], 'write')

with tf.variable_scope('FC2'):
    W2 = tf.get_variable('W2', [120, NumClasses])
    B2 = tf.get_variable('B2', [NumClasses])
    FC2 = tf.matmul(FC1, W2) + B2
    track_memory_access([120, NumClasses], 'read')
    track_memory_access([BatchLength, 120], 'read')
    track_memory_access([BatchLength, NumClasses], 'write')

# Define loss, optimizer and accuracy
with tf.name_scope('loss'):
    Loss = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits_v2(
        labels=OneHotLabels, logits=FC2))

with tf.name_scope('optimizer'):
    Optimizer = tf.train.AdamOptimizer(LearningRate).minimize(Loss)

with tf.name_scope('accuracy'):
    CorrectPredictions = tf.equal(tf.argmax(FC2, 1), tf.argmax(OneHotLabels, 1))
    Accuracy = tf.reduce_mean(tf.cast(CorrectPredictions, tf.float32))

# Initialize and configure session
Init = tf.global_variables_initializer()
config = tf.ConfigProto()
config.gpu_options.allow_growth = True

# Training and evaluation
start_time = time.time()

with tf.Session(config=config) as Sess:
    Sess.run(Init)
    Step = 1
    
    final_train_acc = 0
    final_train_loss = 0
    final_test_acc = 0
    final_precision = 0
    final_recall = 0
    final_f1 = 0
    final_kappa = 0
    
    # Training loop
    while Step <= NumIteration:
        # Training step
        batch_indices = np.random.randint(0, x_train.shape[0], BatchLength)
        batch_xs, batch_ys = x_train[batch_indices], y_train[batch_indices]
        
        _, Acc, L = Sess.run([Optimizer, Accuracy, Loss], 
                            feed_dict={InputData: batch_xs, OneHotLabels: batch_ys, is_training: True})
        
        final_train_acc = Acc
        final_train_loss = L
        
        # Evaluation step
        if Step % EvalFreq == 0:
            test_indices = np.random.randint(0, x_test.shape[0], BatchLength)
            test_xs, test_ys = x_test[test_indices], y_test[test_indices]
            
            final_test_acc = Sess.run(Accuracy, 
                               feed_dict={InputData: test_xs, OneHotLabels: test_ys, is_training: False})
            test_predictions = Sess.run(tf.argmax(FC2, 1), 
                                      feed_dict={InputData: test_xs, OneHotLabels: test_ys, is_training: False})
            test_true_labels = np.argmax(test_ys, axis=1)
            
            # Calculate comprehensive metrics
            final_precision = precision_score(test_true_labels, test_predictions, average='weighted')
            final_recall = recall_score(test_true_labels, test_predictions, average='weighted')
            final_f1 = f1_score(test_true_labels, test_predictions, average='weighted')
            final_kappa = cohen_kappa_score(test_true_labels, test_predictions)
        
        Step += 1

# Calculate training time
end_time = time.time()
training_time = end_time - start_time
samples_processed = NumIteration * BatchLength

# Calculate computational metrics
total_flops = compute_dct_domain_flops(input_size, num_channels, num_kernels, kernel_size, stride)
total_memory_accesses = memory_accesses['read_accesses'] + memory_accesses['write_accesses']
total_memory_access = compute_dct_memory_access(input_size, num_channels, num_kernels, kernel_size, stride)

# Print results
print("\n" + "="*70)
print("FINAL RESULTS - DCT-LeNet on MNIST")
print("="*70)
print(f"Training accuracy:      {final_train_acc:.4f}")
print(f"Training loss:          {final_train_loss:.4f}")
print(f"Test accuracy:          {final_test_acc:.4f}")
print(f"Precision:              {final_precision:.4f}")
print(f"Recall:                 {final_recall:.4f}")
print(f"F1 Score:               {final_f1:.4f}")
print(f"Cohen's Kappa:          {final_kappa:.4f}")
print(f"Total FLOPs:            {total_flops:,}")
print(f"Total memory access:    {total_memory_access:,}")
print("="*70)
# Preprocess the data
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
y_train_original = y_train.copy()  # Keep original labels for metrics
y_test_original = y_test.copy()    # Keep original labels for metrics
y_train = tf.keras.utils.to_categorical(y_train, 10)
y_test = tf.keras.utils.to_categorical(y_test, 10)

# Set the parameters
NumIteration = 2001 # Increased for better training
EvalFreq = 2000
BatchLength = 64
Size = [28, 28, 1]
input_size = [28, 28]
num_channels = 1
LearningRate = 1e-4
num_kernels = [1, 4, 16]  # Modified for better performance
NumClasses = 10
kernel_size = [5, 5]
stride = [2, 2]

# Memory access tracking
memory_accesses = {'read_accesses': 0, 'write_accesses': 0}

def track_memory_access(tensor_shape, access_type='read'):
    global memory_accesses
    if access_type == 'read':
        memory_accesses['read_accesses'] += 1
    else:
        memory_accesses['write_accesses'] += 1

# DCT functions
def dct_2d(x):
    """2D DCT implementation using sequential 1D DCTs"""
    input_shape = x.get_shape().as_list()
    track_memory_access(input_shape, 'read')
    
    # x shape: [channels, batch, height, width]
    # First transpose to put height on last axis: [channels, batch, width, height]
    x_transposed = tf.transpose(x, [0, 1, 3, 2])
    track_memory_access(input_shape, 'write')
    
    # Apply DCT along height (now last axis)
    x_dct_h = tf.spectral.dct(x_transposed, type=2, norm='ortho')
    track_memory_access(input_shape, 'write')
    
    # Transpose back to put width on last axis: [channels, batch, height, width]
    x_back = tf.transpose(x_dct_h, [0, 1, 3, 2])
    track_memory_access(input_shape, 'write')
    
    # Apply DCT along width (last axis)
    x_dct_hw = tf.spectral.dct(x_back, type=2, norm='ortho')
    track_memory_access(input_shape, 'write')
    
    return x_dct_hw

def dct_relu(x, threshold=0.1):
    
    magnitude_squared = x * x
    mask = tf.cast(magnitude_squared > threshold, tf.float32)
   
    """ReLU activation adapted for DCT domain"""
    shape = x.get_shape().as_list()
    track_memory_access(shape, 'read')
    track_memory_access(shape, 'write')
    # Apply ReLU with a threshold to maintain DCT properties
    return mask * x 

def convolution_in_dct_domain(dct_input, out_channels, layer_idx):
    """VGG-style convolution operation in DCT domain"""
    in_shape = dct_input.get_shape().as_list()
    track_memory_access(in_shape, 'read')
    
    batch_size = tf.shape(dct_input)[0]
    
    # Bias parameters (real-valued for DCT)
    bias = tf.get_variable('Bias', [out_channels], dtype=tf.float32)
    track_memory_access([out_channels], 'read')
    
    # VGG-style spectral pooling - more aggressive pooling for deeper layers
    if layer_idx < 2:  # First two layers keep more frequencies
        keep_ratio = 0.85
    else:  # Later layers can afford more aggressive pooling
        keep_ratio = 0.75
        
    keep_h = int(in_shape[1] * keep_ratio)
    keep_w = int(in_shape[2] * keep_ratio)
    dct_input = tf.slice(dct_input, [0, 0, 0, 0],
                       [-1, keep_h, keep_w, in_shape[-1]])
    
    pooled_shape = [in_shape[0], keep_h, keep_w, in_shape[-1]]
    track_memory_access(pooled_shape, 'write')
    
    # Update shape after pooling
    pooled_shape = dct_input.get_shape().as_list()
    
    # Weight parameters (real-valued for DCT)
    w = tf.get_variable('weights', [pooled_shape[1], pooled_shape[2], 
                                   pooled_shape[3], out_channels])
    weight_shape = [pooled_shape[1], pooled_shape[2], pooled_shape[3], out_channels]
    track_memory_access(weight_shape, 'read')
    
    # Element-wise multiplication in DCT domain
    out = []
    for ind in range(out_channels):
        weight_channel = w[:, :, :, ind]  # Shape: [H, W, in_channels]
        track_memory_access([pooled_shape[1], pooled_shape[2], pooled_shape[3]], 'read')
        
        # Multiply input with weight and sum over input channels
        res = tf.multiply(dct_input, tf.expand_dims(weight_channel, 0))  # Broadcasting
        track_memory_access(pooled_shape, 'read')
        track_memory_access(pooled_shape, 'write')
        
        res = tf.reduce_sum(res, axis=3, keepdims=True)  # Sum over input channels
        track_memory_access([pooled_shape[0], pooled_shape[1], pooled_shape[2], 1], 'write')
        
        res = tf.add(res, bias[ind])  # Add bias
        track_memory_access([1], 'read')
        track_memory_access([pooled_shape[0], pooled_shape[1], pooled_shape[2], 1], 'write')
        
        out.append(res)
    
    out = tf.concat(out, axis=3)  # Concatenate along channel dimension
    output_shape = [pooled_shape[0], pooled_shape[1], pooled_shape[2], out_channels]
    track_memory_access(output_shape, 'write')
    
    # Batch normalization
    out = tf.layers.batch_normalization(out, training=True)
    track_memory_access(output_shape, 'read')
    track_memory_access(output_shape, 'write')
    
    # Apply DCT-adapted activation
    return dct_relu(out)

# Updated FLOPS calculation function
def compute_dct_domain_flops(input_size, num_channels, num_kernels, kernel_size, stride):
    total_flops = 0
    
    # Iterate through each convolutional layer
    for i in range(len(num_kernels)):
        output_height = (input_size[0] - kernel_size[0] + 1) // stride[0]
        output_width = (input_size[1] - kernel_size[1] + 1) // stride[1]
        
        # Estimate FLOPs for DCT transformation (fewer operations than FFT)
        flops_dct_input = 3 * input_size[0] * input_size[1] * num_channels
        flops_dct_kernel = 3 * kernel_size[0] * kernel_size[1] * num_channels * num_kernels[i]
        
        total_flops += (flops_dct_input + flops_dct_kernel)
        input_size = (output_height, output_width)
    
    # Fully connected layer FLOPs
    fc_input_size = input_size[0] * input_size[1] * num_kernels[-1]
    fc_output_size = NumClasses
    flops_fc = 2 * fc_input_size * fc_output_size
    total_flops += flops_fc
    
    return total_flops

# Build the DCT-LeNet model
# Reset graph and create placeholders
tf.reset_default_graph()
InputData = tf.placeholder(tf.float32, [None] + Size)
OneHotLabels = tf.placeholder(tf.float32, [None, NumClasses])
is_training = tf.placeholder(tf.bool, name='is_training')

# Transform input to DCT domain
CurrentInput = InputData
# Transpose to apply DCT on spatial dimensions
CurrentInput = tf.transpose(CurrentInput, [3, 0, 1, 2])
# Apply 2D DCT
dctInput = dct_2d(CurrentInput)
# Transpose back to [batch, height, width, channels]
dctInput = tf.transpose(dctInput, [1, 2, 3, 0])

# Create convolutional layers in DCT domain
for N in range(len(num_kernels)):
    with tf.variable_scope('conv' + str(N)):
        dctInput = convolution_in_dct_domain(dctInput, num_kernels[N], N)

# Dynamic batch size handling for flattening
with tf.variable_scope('Flatten'):
    batch_size = tf.shape(dctInput)[0]
    flattened = tf.reshape(dctInput, [batch_size, -1])
    FeatureLength = int(np.prod(dctInput.get_shape().as_list()[1:]))
    track_memory_access([BatchLength, FeatureLength], 'read')
    track_memory_access([BatchLength, FeatureLength], 'write')

# Create fully connected layers
with tf.variable_scope('FC1'):
    W1 = tf.get_variable('W1', [FeatureLength, 120])
    B1 = tf.get_variable('B1', [120])
    FC1 = tf.nn.relu(tf.matmul(flattened, W1) + B1)
    track_memory_access([FeatureLength, 120], 'read')
    track_memory_access([BatchLength, FeatureLength], 'read')
    track_memory_access([BatchLength, 120], 'write')

with tf.variable_scope('FC2'):
    W2 = tf.get_variable('W2', [120, NumClasses])
    B2 = tf.get_variable('B2', [NumClasses])
    FC2 = tf.matmul(FC1, W2) + B2
    track_memory_access([120, NumClasses], 'read')
    track_memory_access([BatchLength, 120], 'read')
    track_memory_access([BatchLength, NumClasses], 'write')

# Define loss, optimizer and accuracy
with tf.name_scope('loss'):
    Loss = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits_v2(
        labels=OneHotLabels, logits=FC2))

with tf.name_scope('optimizer'):
    Optimizer = tf.train.AdamOptimizer(LearningRate).minimize(Loss)

with tf.name_scope('accuracy'):
    CorrectPredictions = tf.equal(tf.argmax(FC2, 1), tf.argmax(OneHotLabels, 1))
    Accuracy = tf.reduce_mean(tf.cast(CorrectPredictions, tf.float32))

# Initialize and configure session
Init = tf.global_variables_initializer()
config = tf.ConfigProto()
config.gpu_options.allow_growth = True

# Training and evaluation
start_time = time.time()

with tf.Session(config=config) as Sess:
    Sess.run(Init)
    Step = 1
    
    final_train_acc = 0
    final_train_loss = 0
    final_test_acc = 0
    final_precision = 0
    final_recall = 0
    final_f1 = 0
    final_kappa = 0
    
    # Training loop
    while Step <= NumIteration:
        # Training step
        batch_indices = np.random.randint(0, x_train.shape[0], BatchLength)
        batch_xs, batch_ys = x_train[batch_indices], y_train[batch_indices]
        
        _, Acc, L = Sess.run([Optimizer, Accuracy, Loss], 
                            feed_dict={InputData: batch_xs, OneHotLabels: batch_ys, is_training: True})
        
        final_train_acc = Acc
        final_train_loss = L
        
        # Evaluation step
        if Step % EvalFreq == 0:
            test_indices = np.random.randint(0, x_test.shape[0], BatchLength)
            test_xs, test_ys = x_test[test_indices], y_test[test_indices]
            
            final_test_acc = Sess.run(Accuracy, 
                               feed_dict={InputData: test_xs, OneHotLabels: test_ys, is_training: False})
            test_predictions = Sess.run(tf.argmax(FC2, 1), 
                                      feed_dict={InputData: test_xs, OneHotLabels: test_ys, is_training: False})
            test_true_labels = np.argmax(test_ys, axis=1)
            
            # Calculate comprehensive metrics
            final_precision = precision_score(test_true_labels, test_predictions, average='weighted')
            final_recall = recall_score(test_true_labels, test_predictions, average='weighted')
            final_f1 = f1_score(test_true_labels, test_predictions, average='weighted')
            final_kappa = cohen_kappa_score(test_true_labels, test_predictions)
        
        Step += 1

# Calculate training time
end_time = time.time()
training_time = end_time - start_time
samples_processed = NumIteration * BatchLength

# Calculate computational metrics
total_flops = compute_dct_domain_flops(input_size, num_channels, num_kernels, kernel_size, stride)
total_memory_accesses = memory_accesses['read_accesses'] + memory_accesses['write_accesses']

# Print results
print("\n" + "="*70)
print("FINAL RESULTS - DCT-LeNet on MNIST")
print("="*70)
print(f"Training accuracy:      {final_train_acc:.4f}")
print(f"Training loss:          {final_train_loss:.4f}")
print(f"Test accuracy:          {final_test_acc:.4f}")
print(f"Precision:              {final_precision:.4f}")
print(f"Recall:                 {final_recall:.4f}")
print(f"F1 Score:               {final_f1:.4f}")
print(f"Cohen's Kappa:          {final_kappa:.4f}")
print(f"Total FLOPs:            {total_flops:,}")
print(f"Total memory access:    {total_memory_accesses:,}")
print("="*70)