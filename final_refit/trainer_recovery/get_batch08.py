def get_batch08(indices):

    return {
        name: value[indices]
        for name, value in tensors08.items()
    }
