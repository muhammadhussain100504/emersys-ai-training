# print("Hello", "World", sep="-", end="\n")
# unicode = u"\U0001f606"
# print(u"\U00001f600")
# raw_string = r"<h1>This is Python<h1/>"
# print(raw_string)

# # is keyword tells you if two variables are at same memory location
# #{AND keyword and & keyword are not same as first is logical operator and second is bitwise}


# num1 = int(input("Enter A Number: "))
# num2 = int(input("Enter A Number: "))
# result = num1 + num2
# if result >= 18 and result <= 25:
#     print("pg 18+")
# elif result > 25 and result < 40:
#     print("can drive")
# else:
#     print('pogo')

"""1. Electricity Bill Calculator
Write a program that takes the number of electricity units consumed and calculates the bill:

First 100 units → Rs. 5 per unit
Next 100 units → Rs. 10 per unit
Above 200 units → Rs. 15 per unit

Use if-else statements to calculate the total bill."""

# units = int(input("Enter Electricity Units: "))
# bill = 0
# if units >= 0:
#     if units<= 100:
#         bill = units*5
#         print("Your bill is: ", bill)
#     elif units <= 200:
#         bill = (100 * 5) + ((units - 100) * 10)
#         print("Your bill is: ", bill)
#     else:
#         bill = (100 * 5) + (100 * 10) + ((units - 200) * 15)
#         print("Your bill is: ", bill)
# else:
#     print("Invalid Number")

"""2. Student Grade & Scholarship Checker
Take input for:

Marks (0–100)
Attendance percentage (0–100)

Rules:

A Grade: marks ≥ 80
B Grade: marks ≥ 70
C Grade: marks ≥ 60
Fail: marks < 60

Scholarship rules:

50% scholarship → A grade and attendance ≥ 90%
25% scholarship → A grade and attendance ≥ 75%
No scholarship → otherwise

Print both the student's grade and scholarship status."""

# marks = int(input("Enter marks from 0-100: "))
# attendance = int(input("Enter your attendance percentage: "))

# if (marks >= 0 and marks <=100) and (attendance >=0 and attendance <=100):
#     if marks >= 80:
#         grade = "A"
#     elif marks >= 70:
#         grade = "B"
#     elif marks >= 60:
#         grade = "C"
#     else:
#         grade = "F"

#     if grade == "A" and attendance >= 90:
#         scholarship = "50% Scholarship"
#     elif grade == "A" and attendance >= 75:
#         scholarship = "75% Scholarship"
#     else:
#         scholarship = "No Scholarship"

#     print ("You get grade: ", grade, "and", scholarship)

# else:
#     print("Invalid, try in the range of 1-100")

"""Write a program that takes:

Account balance
Withdrawal amount
Account type (Savings or Current)
PIN correctness (true or false)

Rules:

If the PIN is incorrect → deny the transaction.
Withdrawal amount must be greater than 0.
Savings accounts must maintain a minimum balance of Rs. 5,000.
Current accounts can withdraw the full balance but cannot go below Rs. 0.
If the withdrawal is valid, display:
"Transaction Successful"
Remaining balance
Otherwise, display the appropriate reason.

Bonus challenge: If the withdrawal amount is greater than Rs. 50,000, require an additional confirmation."""

# acc_balance = int(input("Enter your account balance: "))
# withdrawal_amt = int(input("Enter your withdrawal amount: "))
# account_type = input("Enter your account type, Savings or Current: ")
# account_pin = int(input("Enter your PIN: "))

# balance = acc_balance

# if acc_balance >= 0:

#     if account_pin == 1234:

#         if withdrawal_amt > 0:

#             if account_type == "Savings":

#                 if balance - withdrawal_amt >= 5000:
#                     balance = balance - withdrawal_amt

#                     print("Transaction Successful")
#                     print("Remaining Balance:", balance)

#                 else:
#                     print("Withdrawal Denied: Minimum balance of Rs. 5000 is required")

#             elif account_type == "Current":

#                 if balance - withdrawal_amt >= 0:
#                     balance = balance - withdrawal_amt
#                     print("Transaction Successful")
#                     print("Remaining Balance:", balance)
#                 else:
#                     print("Withdrawal Denied: Insufficient Balance")
#             else:
#                 print("Enter a valid account type")
#         else:
#             print("Withdrawal amount must be greater than 0")
#     else:
#         print("Incorrect PIN")
# else:
#     print("Invalid account balance")


# # Guessing Game
# import random
# guess = int(input("Enter A Number: "))
# jackpot = random.randint(1,100)
# counter = 1

# while guess != jackpot:
#     if guess < jackpot:
#         print("Guess Higher")
#     else:
#         print("Guess Lower")

#     guess = int(input("Enter A Number: "))
#     counter += 1

# print("Correct Answer")
# print("Your Attempts: ", counter)

# Nested Loop
# rows = int(input("Enter the number of rows: "))
# for i in range(1, rows + 1):
#     for j in range(0,i):
#         print("*", end=" ")
#     print("")


# Write a program that takes a number n from the user and calculates the sum of all numbers from 1 to n.

# num = int(input("Enter a number: "))
# sum = 0
# for i in range(1,num+1):
#     sum = sum + i
# print(sum)

# Take a number from the user and print its multiplication table from 1 to 10 using a for loop.
# num = int(input("Enter a number for multiplication table: "))
# table = 1
# for i in range (1, 11):
#     table = i * num
#     print (num, "*", i, "=", table)

# Take a number n from the user and print all prime numbers from 1 to n using for loops.
# n = int(input("Enter a number: "))
# for num in range(2, n + 1):
#     for i in range(2, num):
#         if num % i == 0:
#             break
#     else:
#         print(num)


# a = "hello world"
# print(a[::4])

#  Take a string from the user and count how many characters it contains without using len().
# char = input('Enter a string: ')
# count = 0
# for i in char:
#     count = count + 1 
# print(count)

# Take a string from the user and count the number of vowels (a, e, i, o, u) in it.
# Your program should be case-insensitive, so A and a both count.

# char = input("Enter A String: ")
# count = 0
# for i in char:
#     if 'aeiou' in char.lower():
#         count = count + 1
# print(count)

# Take a string from the user and reverse it without using slicing ([::-1]) or the built-in reverse() function.

# char = input("Enter A String: ")
# reversed_string = ""
# for i in char:
#     reversed_string = i + reversed_string

# print(reversed_string)

# Take a string from the user and determine whether it is a palindrome.
# A palindrome reads the same forwards and backwards.

# char = input("Enter A word: ")
# reversed_string = ""
# for i in char:
#     reversed_string = i + reversed_string

# if char == reversed_string:
#     print("Palindrome")
# else:
#     print("Not a palindrome")

# Create a list of numbers and use a for loop to calculate:
# The sum of all elements
# The average of the elements

# num = [10,20,30,40,50]
# sum = 0
# average = None
# for i in num:
#     sum = sum + i

# average = sum/ len(num)

# Medium — Find Largest & Smallest
# Take a list of numbers and find the largest and smallest number using a for loop.
# numbers = [10,20,30,40,50]
# max = numbers[0]
# min = numbers[0]
# for i in numbers:
#     if i > max:
#         max = i

#     if i < min:
#         min = i

# print(max)
# print(min)

# Given a list containing duplicate values, create a new list containing only unique values.
# list1 = [1,2,3,3,4,5,5,6,7]
# list2 = []
# for i in list1:
#     if i not in list2:
#         list2.append(i)

# print(list2)

# Given a list of numbers, find the second largest unique number.
# list1 = [10, 45, 23, 89, 45, 67, 89, 34]
# largest = list1[0]
# second_largest = list1[0]
# for i in list1:
#     if i > largest:
#         second_largest = largest
#         largest = i
#     elif i > second_largest and i != largest:
#         second_largest = i
# print("Largest:", largest)
# print("Second largest:", second_largest)

"""1. Easy — Access & Calculate

Given:

numbers = (10, 20, 30, 40, 50)

Using a for loop:

Print every element
Calculate and print the sum"""

# numbers = (10, 20, 30, 40, 50)
# sum = 0
# for i in numbers:
#     print(i)
#     sum = sum + i

# print("sum: ",sum)

# numbers = (45, 12, 89, 23, 67, 5, 34)
# Find the largest and smallest values using a for loop.
# numbers = (45, 12, 89, 23, 67, 5, 34)
# max = numbers[0]
# min = numbers[0]
# for i in numbers:
#     if i > max:
#         max = i
#     if i < min:
#         min = i
# print(max, min)


# Take a number from the user and count how many times it appears in the tuple.
# numbers = (10, 20, 10, 30, 20, 10, 40, 30, 10)
# List1 = []
# user = int(input("Enter A Number: "))
# for i in numbers:
#     if user == i:
#         List1.append(i)
# print("The number: ",user, "Appeared", len(List1), "times")

"""numbers = [1, 2, 2, 3, 4, 4, 5, 5, 6]
Convert the list into a set and print it.
Expected:
{1, 2, 3, 4, 5, 6}
Then print how many unique numbers there are."""

# numbers = [1, 2, 2, 3, 4, 4, 5, 5, 6]
# set_num = set(numbers)
# print(set_num)

# Find the elements that are present in both sets.

# set1 = {1, 2, 3, 4, 5}
# set2 = {4, 5, 6, 7, 8}
# common_elements = set()

# for item in set1:
#     if item in set2:
#         common_elements.add(item)

# print(common_elements)

# Find all elements that exist in either set but NOT both.
# set1 = {1, 2, 3, 4, 5}
# set2 = {4, 5, 6, 7, 8}
# set3 = set()
# for i in set1:
#     if i not in set2:
#         set3.add(i)

# for i in set2:
#     if i not in set1:
#         set3.add(i)

# print(set3)

# student = {
#     "name": "Hussain",
#     "age": 21,
#     "grade": "A"
# }

# student['grade'] = 'A+'

# for i in student:
#     print(i,":",student[i])

# Using a for loop, find:
# The student with the highest marks
# The highest marks

# marks = {
#     "Ali": 78,
#     "Ahmed": 92,
#     "Hassan": 85,
#     "Usman": 67,
#     "Bilal": 88
# }
# mark = 0
# student = ''
# for i in marks:
#     if marks[i] > mark:
#         mark = marks[i]
#         student = i
# print (student, mark)
        
# Take a sentence from the user and create a dictionary that counts how many times each word appears.

# sentence = input("Enter a sentence: ")
# split_sentence = sentence.split()
# for i in split_sentence:
#     if i in dictionary:
#         dictionary[i] += 1
#     else:
#         dictionary[i] = 1
# print(dictionary)

# sys.getrefcount() tells you how many variables are pointing at a particular memory address

# dictionary = {3}
# print(id(dictionary))

# Create a function called greet() that takes a person's name as an argument and prints:
# def greet(name):
#     print("Hello", name, "Welcome to Python")

# greet("Hussain")
# greet("Ali")

"""Create a function called calculator() that takes three arguments:

First number
Second number
Operator (+, -, *, /)

The function should perform the requested operation and return the result."""

# def calculator(a, b, ope):
#     # Check if both inputs are valid numbers
#     if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
#         return "Invalid arguments"

#     # Perform the requested operation
#     if ope == "+":
#         return a + b
#     elif ope == "-":
#         return a - b
#     elif ope == "*":
#         return a * b
#     elif ope == "/":
#         if b == 0:
#             return "Cannot divide by zero"
#         return a / b
#     else:
#         return "Invalid Operation"

# # Test calls
# print(calculator(2, 3, "+"))      # Output: 5
# print(calculator(10, 2, "/"))     # Output: 5.0
# print(calculator(5, 0, "/"))      # Output: Cannot divide by zero
# print(calculator(4, 3, "%"))      # Output: Invalid Operation

# Create a function called is_prime() that takes a number and determines whether it is prime.
# The function should return True or False.

# def student_result(name, marks):
#     if isinstance(name, str) and isinstance(marks, int):
#         if marks >= 80 and marks <= 100:
#             grade = "A"
#         elif marks >= 70 and marks <= 79:
#             grade = "B"
#         elif marks >= 60 and marks <= 69:
#             grade = "C"
#         elif marks >= 50 and marks <= 59:
#             grade = "D"
#         else:
#             grade = "Fail"

#         return name, grade
#     else:
#          return "Invalid Input"

# name , grade = student_result("Hussain", 80)
# print("Name: ",name)
# print("Grade: ",grade)

"""
0 = 1
1 = 1
2 = 2
3 = 5
"""
          
# def fibonacci(months):
#     if months == 0 or months == 1:
#         return 1
#     else:
#         return fibonacci(months -1) + fibonacci(months - 2)
        

# print(fibonacci(48))

# # Lambda functions
# square = lambda x: x**2
# print(square(9))

"""Create a lambda function that takes a number and returns:

"Even" if the number is even
"Odd" if the number is odd"""

# even_odd = lambda x: "Even" if x % 2 ==0 else "Odd"

# print(even_odd(1020))

# Create a lambda function that takes two numbers and returns the larger number.

# large_number = lambda x,y: x if x>y else y
# print(large_number(55,40))

# # Use a lambda function with filter() to create a new list containing only the even numbers.
# numbers = [10, 15, 22, 31, 40, 53, 64, 77, 80]
# filter_func = filter(lambda x: x%2==0, numbers)
# print(list(filter_func))

# List Comprehension
# # Use list comprehension to create a new list containing the square of each number.
# numbers = [1, 2, 3, 4, 5, 6]
# L2 = [number**2 for number in numbers]
# print(L2)

# Use list comprehension to create a list containing only the even numbers.
# numbers = [10, 15, 22, 31, 40, 53, 64, 77, 80]
# L2 = [number for number in numbers if number%2==0]
# print(L2)

# Use list comprehension to convert each temperature to Fahrenheit.
# celsius = [0, 10, 20, 30, 40]
# # Fahrenheit = (Celsius * 9/5) + 32
# L2 = [(temp*9/5+32) for temp in celsius]
# print(L2)

"""Use one list comprehension to:

Select only numbers that are even
Square those numbers"""

# numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
# L2 = [number**2 for number in numbers if number %2 == 0]
# print(L2)

"""Use dictionary comprehension to create:
So each number is the key and its square is the value."""

# numbers = [1, 2, 3, 4, 5]
# Dict = {items:items ** 2 for items in numbers}
# print(Dict)

"""Use dictionary comprehension to create a dictionary where:

Key = number
Value = cube of number"""

# numbers = [1, 2, 3, 4, 5, 6]
# dict = {item:item ** 3 for item in numbers}
# print(dict)

"""Use dictionary comprehension to create a dictionary containing only even numbers, where:

Key = number
Value = square of number"""

# numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
# dic = {item:item ** 2 for item in numbers if item % 2 == 0}
# print(dic)

"""Use dictionary comprehension to create a new dictionary containing only students who passed (marks >= 60).

But instead of storing their marks, store their grade:

80+ → "A" 
70–79 → "B"
60–69 → "C" """

# students = {
#     "Ali": 85,
#     "Ahmed": 72,
#     "Hassan": 91,
#     "Usman": 58,
#     "Bilal": 67
# }

# dic = {name: "A" if marks >= 80 else "B" if marks >= 70 else "C"
#     for name, marks in students.items()
#     if marks >= 60}

# print(dic)

"""  Iterators, Iterations, Iterables

Iteration ka matlab hai kisi list, tuple, ya string ke elements par ek ek karke jaana (process/loop karna). Jab aap ek for loop chalate hain taake collection ke har item par koi action perform kar sakein, to us poore process ya amal ko iteration kehte hain.

Iterable har wo object hota hai jiske andar ke elements par aap iteration kar sakte hain (yaani jise for loop me istemal kiya ja sakta hai). Agar kisi object par iter() function chalaya ja sake ya dir() func ko dekhein agr usme __iter__() method majood ho, to wo Iterable hai. Examples me Lists, Tuples, Strings, aur Dictionaries shamil hain.

Iterator wo actual object hota hai jo state ko track rakhta hai aur ek waqt me sirf ek element return karta hai. Jab aap iter() function me kisi Iterable ko dalte hain, to wo ek Iterator ban jata hai. Iterator me next() function (ya __next__() method) ka istemal karke agla element hasil kiya jata hai. Jab sare elements khatam ho jaate hain, to ye StopIteration error deta hai.

  """

"""Generators Python me iterators banane ka ek aasan aur memory-efficient tarika hain.

Normal functions me jab hum values return karte hain to return keyword ka istemal hota hai, lekin Generator functions me yield keyword ka istemal kiya jata hai.


return function ko poori tarah khatam kar deta hai, jab ke yield function ki execution ko wahi roak (pause) deta hai aur value return karta hai. Jab agli baar function call hota hai, to wo wahi se dobara chalna shuru karta hai jahan se pause hua tha."""

# Range func from generators

# def my_range(start, end): 
#       current = start
#       while current < end:
#         yield current
#         current += 1

# for num in my_range(1,10):
#     print(num)
