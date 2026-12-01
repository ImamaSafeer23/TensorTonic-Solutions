def gradient_descent_quadratic(a: float, b: float, c: float, x0: float, lr: float, steps: int) -> float:
    """
    Returns the final scalar x after the requested iterations.
    """
    # Calculate f(x)
    # f(x) = ax^2 + bx + c
    #a = float(input('Enter a: '))
    #b = float(input('Enter b: '))
    #c = float(input('Enter c: '))
    x = x0
    #f_x = (a*x**2) + (b*x) + (c)
    #print('f(x)', f_x)
    
    # Define learning rate
    #lr = float(input('Enter learning rate: '))
    # Repeat iteration to compute gradient descend
    #steps = int(input('Enter number of steps: '))
    for i in range(steps):
      # Calculate dervateive of f(x) i.e. the gradient
      # f'(x) = 2ax + b
      gradient = 2*a*x + b
      #print('gradient', gradient)
      # Calculate magnitude of update
      update_magnitude = lr * gradient
      #print('Update magnitude', update_magnitude)
      # Update the value of x
      x = x - update_magnitude
      #print('Updated value of x', x)
    # Display the final optimized value of x.
    return float(x)
gradient_descent_quadratic(1, -4, 3, 0, 0.1, 50)