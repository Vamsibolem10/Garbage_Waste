import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model

def build_efficientnet_b0(num_classes=10):
    """
    Builds the EfficientNet-B0 model architecture as described in the abstract.
    Pretrained on ImageNet and ready for fine-tuning or inference.
    """
    base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Adding custom top layers for the 10 waste categories
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x) # Common dropout for EfficientNet
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    return model

if __name__ == "__main__":
    # Example usage: build and save the architecture
    model = build_efficientnet_b0(num_classes=10)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # Save the architecture/initial model if it doesn't exist
    import os
    if not os.path.exists("model"):
        os.makedirs("model")
    
    model.save("model/waste_model_architecture.h5")
    print("EfficientNet-B0 architecture built and saved to model/waste_model_architecture.h5")
    model.summary()
