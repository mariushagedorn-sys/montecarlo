import numpy as np
from collections.abc import Callable
from typing import Any

class RandomInput:
    """Basic class for representing random variables""" 
    def sample(self, rng: np.random.Generator) -> Any:
        ...

class Model(RandomInput):
    """Model accepts things that rng can be called on"""
    def __init__(self, model: Callable[[np.random.Generator], Any]) -> None:
        self.model = model

    def sample(self, rng: np.random.Generator) -> Any:
        return self.model(rng)

class Constant(RandomInput):
    """Just need some value and will always return it upon calling sample"""
    def __init__(self, value: Any):
        self.value = value
    def sample(self, rng:  np.random.Generator) -> Any:
        return self.value

class Emperical(RandomInput):
    """Give any list or tuple or array and gets the back at random"""
    def __init__(self, samples: list[Any]):
        self.samples = samples
    def sample(self, rng:  np.random.Generator) -> Any:
        return rng.choice(self.samples)

class Normal(RandomInput):
    """Normal distribution return"""
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std
    def sample(self, rng:  np.random.Generator) -> float:
        return rng.normal(self.mean,self.std)

class Uniform(RandomInput):
    """Normal distribution return"""
    def __init__(self, low, high):
        self.low = low
        self.high = high
    def sample(self, rng:  np.random.Generator) -> float:
        return rng.uniform(self.low,self.high)      


def Montecarlo(Function: Callable, 
               Methods: list[Callable], 
               rng: np.random.Generator,
               N_length: int
               ) -> np.ndarray:
    """
    Function generates an example output of a function, from a given input Class, the class needs to contain the sample function.

    Args:
        Function (function): A function that should only takes float arguments.
        Methods (List[Callable]): A list containing Classes needed to generate the random numbers for Function.
        rng (np.random.Generator): The generator used to generate random numbers.
        N_length (int): The length of the output array.
    
    Returns:
        np.ndarray of length N_length   
    """
    Function_input = np.zeros((len(Methods),N_length))

    for i in range(len(Methods)):
        for j in range(N_length):
            Function_input[i,j] = Methods[i].sample(rng)

    Output = np.zeros(N_length)

    for i in range(N_length): #Expects function to only take float inputs
        Output[i] = Function(*Function_input[:,i])

    return Output