import numpy as np
from collections.abc import Callable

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