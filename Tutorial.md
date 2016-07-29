# Tutorial

# Warning TFH is going under major redesign

## Basic TensorFlow tutorial

https://www.tensorflow.org/versions/r0.9/tutorials/index.html

## TensorFlowHelper tutorial

The Goal of TFH is to help you quickly prototype Machine Learning model with TF. When dealing with ML models, most specifically Neural Networks, the programmer must consider the dimension that is output from each layer in the Neural Network and adjust the model in next layer to work correctly, loading and saving models, and readjusting the model itself. These are the things that TFH aims to help.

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

In this example we will take a look at the concept of Layers in TFH. Layer is something with an input and an output. Bellow is the code we will be walking through. We will be creating one layer, a `tfh.FeedForwardLayer`, TFH has many type of layers, this is only one of them.

    sess = tf.Session()

    data_input = tf.placeholder(tf.float32, shape=[None, 1])

    layer_1_feed_forward = tfh.FeedForwardLayer(features_out=2, features_in=1, name="FFLayer")
    layer_1_output = layer_1_feed_forward.connect(data_input)

    sess.run(tf.initialize_all_variables())

    data_batch = [[1], [2], [3], [4]]
    print(sess.run(layer_1_output, feed_dict={data_input: data_batch}))


#### Explanation

Create an TensorFlow Session `sess = tf.Session()` this will be used by TensorFlow to manage all of its computational graph model (variables).

Create an entry point in the computational graph `data_input = tf.placeholder(tf.float32, shape=[None, 1])` we are specifying that data_input will have a shape of an Array of unknown length, inside being an array of length 1.

Create our first layer, a Feed Forward layer (more info [Feedforward Neural Network](https://en.wikipedia.org/wiki/Feedforward_neural_network)) `layer_1_feed_forward = tfh.FeedForwardLayer(...)` we are specifying that the FFL will have features input to it of size 1 `features_in=1`, output features of size 2 `features_out=2`, and will be named FFLayer `name="FFLayer"`

Connect our first layer `layer_1_feed_forward` to the input `data_input` with
`layer_1_output = layer_1_feed_forward.connect(data_input)`

Our first layer `layer_1_feed_forward` have weight inside it so we have initialize it in our Session with `sess.run(tf.initialize_all_variables())` By running this `tfh.FeedForwardLayer` automatically initialize its weight to random. Note that **initialization must be done after calling connect**. Since only when connect is called that the TensorFlow variable is registered into the active session.

Prepare some dummy data to feed our 1 layer network `data_bath = [[1], [2], [3], [4]]`

Tell our Session to evaluate the output `layer_1_output` when our input `data_input` is `data_batch` with `sess.run(layer_1_output, feed_dict={data_input: data_batch})` and print it out to the console `print(...)`

#### Running

You should see something like this, of course the numbers will not match since it is initialize randomly.

    [[ 0.0326836   0.14509106]
     [-0.03463281  0.19018212]
     [-0.10194921  0.23527318]
     [-0.16926563  0.28036425]]

Now let's try breaking it. Let's say we made a mistake and intended to have the layer be input with 2 features but only gave 1. Try changing `features_in=1` to `features_in=2` and try running the program. You should see something like this

> TensorFlow Helper Error : ('FFLayer set_input', 'features_in is set twice and do not Match', 'Previous Value : 2', 'Current Value : 1')

Since `tfh.FeedForwardLayer` automatically resize itself to its input (try removing `features_in` it will automatically detect the input features length) but we specified that `features_in=2` so once the incorrect shape tensor is inputted the Error is raised. It is a good thing that we named our layer, as you can see it in the error message and go fix our code.

#### Exercise

Try chaining multiple layers and see how things work in TensorFlow.

### Neural Network Example

As seen in the example before, create multiple layers can be quite tedious. Here's where `tfh.NeuralNetwork` comes in. Bellow is the code we will be walking through. We will be creating 3 `tfh.FeedForwardLayer`. This is what we call a 4 Layer Feed Forward Neural Network (1 input layer, **2** hidden layer, **1** output layer).

    sess = tf.Session()

    x_input = tf.placeholder(tf.float32, shape=[None, 1])

    main_nn = tfh.NeuralNetwork(
        name="Main_Network",
        layers=[
            tfh.FeedForwardLayer(features_out=2, name="FFLayer-1"),
            tfh.FeedForwardLayer(features_out=5, name="FFLayer-2"),
            tfh.FeedForwardLayer(features_out=3, name="FFLayer-3"),
        ]
    )

    y_hypothesis = main_nn.connect(x_input)

    sess.run(tf.initialize_all_variables())

    data_batch = [[1], [2], [3], [4]]
    print(sess.run(y_hypothesis, feed_dict={x_input: data_batch}))

#### Explanation

Create an TensorFlow Session `sess = tf.Session()`

Create an entry point in the computational graph `x_input = tf.placeholder(tf.float32, shape=[None, 1])` we will now be using more *data-scientific* naming convention.

Create our neural network, which is just a fancy word for multiple layers of neurons, `main_nn = tfh.NeuralNetwork(...)` the NN being name "Main_Network", and has 3 layers, "FFLayer-1", "FFLayer-2", and "FFLayer-3" respectively.

Connect our neural network `main_nn` to the input `x_input` with `y_hypothesis = main_nn.connect(x_input)` The `tfh.NeuralNetwork(...)` automatically chain all the layers output to input of the next one. And since the `tfh.FeedForwardLayer` automatically detect the input features length we do not have to specify `features_in`.

And the rest of the code is the same as the Layer Example.

#### Running

You should see something like this, and of course the numbers will not match since it is initialize randomly.

    [[ 0.12332352  0.06774948  0.08768098]
     [ 0.12865065  0.06379925  0.08537171]
     [ 0.13397777  0.05984901  0.08306244]
     [ 0.13930491  0.05589877  0.08075317]]

Now let's do some safty checking, as Neural Network can get quite complex we do not want the first layer to automatically scale as the input, as it will cause problems once we start loading and saving weights (variable values in the NN). We can use the nifty `features_in` but we will show you another way by using `tfh.ValidationLayer`

    ...
    layers=[
        tfh.ValidationLayer(shape=[None, 1], dtype=tf.float32),
        tfh.FeedForwardLayer(features_out=2, name="FFLayer-1"),
        ...

`tfh.ValidationLayer` does nothing to the data but will throw an Error if the input shape and data-type do not match the specified value.

It is generally good practice to always have it as the first and the last layer of a `tfh.NeuralNetwork`. You do not need to worry about performance overhead since there isn't any. The validation is only done when calling `tfh.NeuralNetwork.connect()`.

#### Exercise

Now try adding a `tfh.ValidationLayer` as the last layer as well.