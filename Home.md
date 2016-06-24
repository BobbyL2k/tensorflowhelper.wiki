# Welcome to the TensorFlowHelper

## Note

TensorFlowHelper is tested only on TensorFlow r0.7 and r0.8. But any version higher than r0.7 should do just fine. We recommend using the latest release for better performance. TFH is tested with Python3.4 but have been able to run on Python2.7, but is not recommended.

## Getting Started

1. [Install TensorFlow](https://www.tensorflow.org/versions/r0.8/get_started/os_setup.html#download-and-setup)

2. Clone the repository into your workspace  
   `$ cd /path/to/your/workspace/`  
   `$ git clone https://github.com/BobbyL2k/tensorflowhelper.git`

3. Done

## Tutorial

The Goal of TFH is to help you quickly prototype Machine Learning model with TF. When dealing with ML models, most specifically Neural Networks, the programmer must consider the dimension that is output from each layer in the Neural Network and adjust the model in next layer to work correctly.

Here's a simple template

    import tensorflow as tf
    import tensorflowhelper as tfh

    def main():
        """Entry point function"""
        # Insert code here

    if __name__ == "__main__":
        try:
            main()
        except tfh.utilities.TFHError as tfh_error:
            print(tfh_error)

If TensorFlowHelper encounter an error in you model such as incompatible shape or data type, it will throw an `tfh.utilities.TFHError` exception that needs to be catch.

### Layer Example

In this example we will take a look at the concept of Layers in TFH. Layer is something with an input and an output. Bellow is the code we will be walking through.

    sess = tf.Session()

    data_input = tf.placeholder(tf.float32, shape=[None, 1])

    layer_1_feed_forward = tfh.FeedForwardLayer(features_out=2, features_in=1, name="FFLayer")
    layer_1_output = layer_1_feed_forward.connect(data_input)

    sess.run(tf.initialize_all_variables())

    data_bath = [[1], [2], [3], [4]]
    print(sess.run(layer_1_output, feed_dict={data_input: data_bath}))


Create an TensorFlow Session `sess = tf.Session()` this will be used by TensorFlow to manage all of its computational graph model (variables).

Create an entry point in the computational graph `data_input = tf.placeholder(tf.float32, shape=[None, 1])` we are specifying that data_input will have a shape of an Array of unknown length, inside being an array of length 1.

Create our first layer, a Feed Forward layer (more info [Feedforward Neural Network](https://en.wikipedia.org/wiki/Feedforward_neural_network)) `layer_1_feed_forward = tfh.FeedForwardLayer(...)` we are specifying that the FFL will have features input to it of size 1 `features_in=1`, output features of size 2 `features_out=2`, and will be named FFLayer `name="FFLayer"`

Connect our first layer `layer_1_feed_forward` to the input `data_input` with  
`layer_1_output = layer_1_feed_forward.connect(data_input)`

Our first layer `layer_1_feed_forward` have weight inside it so we have initialize it in our Session with `sess.run(tf.initialize_all_variables())` By running this `tfh.FeedForwardLayer` automatically initialize its weight to random.