import numpy as np


def Montecarlo(Function: callable,Variables: list[str,],rng,N_length: int) -> np.ndarray:
    
    Function_input = np.zeros(len(Variables),N_length)

    for i in range(len(Variables)):
        Type,*Values = Variables[i]

        if Type == "constant":
            if len(Values) != 1:
                raise ValueError("Constant must have only one value in Values")
            Function_input[i,:] = Values[0]

        if Type == "normal":
            if len(Values) != 2:
                raise ValueError("Normal must have only two value in Values")
            Function_input[i,:] = rng.normal(*Values,size=N_length)