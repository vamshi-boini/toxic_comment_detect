from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding
from tensorflow.keras.layers import Conv1D
from tensorflow.keras.layers import GlobalMaxPooling1D
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout

def build_cnn(vocab_size,max_len):

    model = Sequential()

    model.add(
        Embedding(vocab_size,128,input_length=max_len)
    )

    model.add(
        Conv1D(128,5,activation='relu')
    )

    model.add(
        GlobalMaxPooling1D()
    )

    model.add(Dropout(0.3))

    model.add(Dense(1,activation='sigmoid'))

    model.compile(
        loss='binary_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    return model