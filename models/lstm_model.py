from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout

def build_lstm(vocab_size,max_len):

    model = Sequential()

    model.add(
        Embedding(vocab_size,128,input_length=max_len)
    )

    model.add(
        LSTM(64,return_sequences=False)
    )

    model.add(Dropout(0.3))

    model.add(Dense(1,activation='sigmoid'))

    model.compile(
        loss='binary_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    return model