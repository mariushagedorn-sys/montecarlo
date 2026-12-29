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
               Variables: list[list[str, float|float,float|list[float] ]], 
               rng: np.random.Generator,
               N_length: int
               ) -> np.ndarray:
    """
    Function generates an example output of a function, from a given input distribution.

    Args:
        Function (function): A function that should only takes float arguments.
        Variables (List[List[differs]]): A list containing functionvariables types and iputs, order should match order in Function.
        rng (np.random.Generator): The generator used to generate random numbers.
        N_length (int): The length of the output array.
    
    Returns:
        np.ndarray of length N_length
    
    Raises:
        ValueError: If the inputs dosent match the type in Variables
    
    
    """
    Function_input = np.zeros((len(Variables),N_length))

    for i in range(len(Variables)):
        Type,*Values = Variables[i] #Values differ for each type

        if Type == "constant": #List[..., (str,float), ...]
            if len(Values) != 1:
                raise ValueError("Constant must have only one value in Values")
            Function_input[i,:] = Values[0]

        if Type == "normal": #List[..., (str,float,float), ...]
            if len(Values) != 2:
                raise ValueError("Normal must have only two value in Values")
            Function_input[i,:] = rng.normal(*Values,size=N_length)

        if Type == "poisson": #List[..., (str,float), ...]
            if len(Values) != 1:
                    raise ValueError("Poisson must have only one value in Values")
            Function_input[i,:] = rng.poisson(*Values,size=N_length)

        if Type == "empirical": #List[..., (str,List[float, ...]), ...]
            if len(Values) != 1:
                raise ValueError("Empirical must have only one value in Values, a list of measured floats")
            Function_input[i,:] = rng.choice(*Values,size=N_length)

        if Type == "uniform": #List[..., (str,float,float), ...]
            if len(Values) != 2:
                raise ValueError("Uniform must have start and stop inputs.")
            Function_input[i,:] = rng.uniform(*Values,size=N_length)

    Output = np.zeros(N_length)

    for i in range(N_length): #Expects function to only take float inputs
        Output[i] = Function(*Function_input[:,i])

    return Output