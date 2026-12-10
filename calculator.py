def calculator():
    print("Simple Arithmetic Calculator")
    print("Operations: + (Add), - (Subtract), * (Multiply), / (Divide)")
    print("Type 'exit' to quit.\n")

    while True:
        op = input("Choose operation (+, -, *, /) or 'exit': ").strip().lower()
        
        if op == "exit":
            print("Calculator closed.")
            break

        if op not in ("+", "-", "*", "/"):
            print("Invalid operator. Please enter +, -, *, or /.\n")
            continue

        try:
            num1 = float(input("Enter first number: "))
            num2 = float(input("Enter second number: "))
        except ValueError:
            print("Invalid input. Please enter numeric values only.\n")
            continue

        if op == "+":
            result = num1 + num2
        elif op == "-":
            result = num1 - num2
        elif op == "*":
            result = num1 * num2
        elif op == "/":
            if num2 == 0:
                print("Error: Division by zero is not allowed.\n")
                continue
            result = num1 / num2

        print(f"Result: {num1} {op} {num2} = {result}\n")


if __name__ == "__main__":
    calculator()
def square(number):
    return number * number

print("Square of 5:", square(5))