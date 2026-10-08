"""  *) OOP is a very practical concept basically which can be used to create your own data types, suppose you make your own app by list tuples int etc or you can make your app by creating your own data type which has funcs which you specifically wanted to build that app. 
     *) Python k objects are also mutable, like lis ts, dict, sets change on their exact memory, so objects can be changed on their exact memory.
""" 
"""  Polymorphism (Many Forms) {Aik parent me or aik child me same method hai or child ka object bana k call kia to child ka method override krdega parent k method ko} --> method overriding, method overloading, operator overloading   """

"""" IMPORTANT!! use a good quality headphones and play binomaial beats while coding, you wont lose focus"""
# class Atm:

#     def __init__(self):
#         self.pin = ""
#         self.balance = 0
#         self.menu()

#     def menu(self):

#         while True:

#             ask = input("""
# Hey, welcome to the ATM. What would you like to do?

# 1. Create PIN
# 2. Deposit Amount
# 3. Withdraw Amount
# 4. Check Balance
# 5. Exit

# Enter your choice: """)

#             if ask == "1":
#                 self.pin_create()

#             elif ask == "2":
#                 self.deposit_amount()

#             elif ask == "3":
#                 self.withdraw_amount()

#             elif ask == "4":
#                 self.check_balance()

#             elif ask == "5":
#                 print("Thank you for using the ATM.")
#                 break

#             else:
#                 print("Invalid choice. Please try again.")

#     def pin_create(self):
#         self.pin = input("Enter the PIN: ")
#         print("PIN created successfully.")

#     def deposit_amount(self):
#         temp = input("Enter the PIN: ")

#         if temp == self.pin:
#             amount = int(input("Enter deposit amount: "))

#             if amount > 0:
#                 self.balance = self.balance + amount
#                 print("Amount deposited successfully.")
#                 print("Current balance:", self.balance)
#             else:
#                 print("Amount must be greater than 0.")

#         else:
#             print("Incorrect PIN.")

#     def withdraw_amount(self):
#         temp = input("Enter the PIN: ")

#         if temp == self.pin:
#             amount = int(input("Enter withdrawal amount: "))

#             if amount <= 0:
#                 print("Amount must be greater than 0.")

#             elif amount <= self.balance:
#                 self.balance = self.balance - amount
#                 print("Please collect your cash.")
#                 print("Remaining balance:", self.balance)

#             else:
#                 print("Insufficient balance.")

#         else:
#             print("Incorrect PIN.")

#     def check_balance(self):
#         temp = input("Enter the PIN: ")

#         if temp == self.pin:
#             print("Your balance is:", self.balance)

#         else:
#             print("Incorrect PIN.")


# # # class Student:
# # #     def __init__(self, name, age, marks):
# # #         self.name = name
# # #         self.age = age
# # #         self.marks = marks

# # #     def display_info(self):
# # #         name = self.name
# # #         print("Name", name)
# # #         age = self.age
# # #         print("Age", age)
# # #         marks = self.marks
# # #         print("Marks", marks)


# # # student1 = Student("Hussain", 22, 85)
# # # student2 = Student("Umer", 21, 86)

# student1.display_info()

# class Fraction:
#     def __init__(self, n, d):
#         self.n = n
#         self.d = d

#     def __str__(self):
#         return "{}/{}".format(self.n, self.d)

#     def __add__(self, other):
#        temp_num = self.n * other.d + self.d * other.n
#        temp_den = self.d * other.d
#        return "{}/{}".format(temp_num,temp_den)

#     def __sub__(self, other):
#         temp_num = self.n * other.d - self.d * other.n
#         temp_den = self.d * other.d
#         return "{}/{}".format(temp_num,temp_den)
    
#     def __mul__(self, other):
#         temp_num = self.n * other.n
#         temp_den = self.d * other.d
#         return "{}/{}".format(temp_num,temp_den)
    
#     def __truediv__(self, other):
#         temp_num = self.n * other.d 
#         temp_den = self.d * other.n
#         return "{}/{}".format(temp_num,temp_den)


"""Create a Student class with name, age, and marks.
Create two objects and show that each object has its own values."""

"""Create a Student class with a class variable school_name.
Show that all students share the same school name."""

# class Student:
#     school_name = "ABC Academy"
#     def __init__(self,name,age,marks):
#         self.name = name
#         self.age = age
#         self.marks = marks
#         self.display_info()
#         self.is_passed()

#     def display_info(self):
#         print("Name:", self.name, ", School Name:", Student.school_name)

#     def is_passed(self):
#         if self.marks >= 50:
#             print("Student Is Pass")
#         else:
#             print("Student Is Fail")


# st1 = Student("Hussain", 22, 100)
# st2 = Student("Umer", 21, 100)
# st3 = Student("Shaheer", 21, 99)


""" Create two classes: Teacher and Department.

1. Create the Teacher class:

Attributes: name, subject

Constructor (__init__): Initializes name and subject.

Method get_details(): Returns a formatted string like: "Prof. Ali (Mathematics)".

2. Create the Department class:

Attributes: dept_name, head_teacher (this will hold a Teacher object)

Constructor (__init__): Accepts dept_name and a Teacher object.

Method display_department(): Prints the department name and calls the head_teacher's get_details() method to display who heads the department.
"""

# class Teacher:
#     def __init__(self, name, subject):
#         self.name = name
#         self.subject = subject
        

#     def get_details(self):
#         return "{} ({})".format(self.name, self.subject)

# class Department:
#     def __init__(self, dept, head_teacher):
#         self.dept_name = dept
#         self.head_teacher = head_teacher

#     def display_department(self):
#         print(self.dept_name, self.head_teacher.get_details())

# teach = Teacher("Prof. Naeem", "Mathematics")
# cs = Department("Computer Science", teach)
# cs.display_department()

# class my_range:
#     def __init__(self, start, end):
#         self.start = start
#         self.end = end

#     def __iter__(self):
#         return my_range_iterator(self)

# class my_range_iterator:
#     def __init__(self, ite_object):
#         self.iterator = ite_object
         
#     def __iter__(self):
#         return self

#     def __next__(self):
#         if self.iterator.start >= self.iterator.end:
#             raise StopIteration

#         current = self.iterator.start
#         self.iterator.start = self.iterator.start + 1
#         return current

"""Create a Student class.

Requirements:

Instance variables:
name
marks
Class variable:
school_name = "ABC School"
Create 3 student objects.
Create a method display_info() that prints:
"""

# class Student:
#     school_name = "SM Public Academy"
#     def __init__(self, name, marks):
#         self.name = name
#         self.marks = marks

#     def display_info(self):
#         print("Name", self.name, "\nMarks", self.marks, "\nSchool", Student.school_name )


# st1 = Student("Hussain", 89)
# st2 = Student("Umer", 89)
# st3 = Student("Shaheerr", 89)

# st1.display_info()
# st2.display_info()
# st3.display_info()

"""Create a Temperature class.

Requirements:

Instance variable:
celsius
Create a method:
to_fahrenheit()
Create a static method:
is_freezing(temp)
The static method should return True if the temperature is 0°C or below, otherwise False.

"""
# class Temperature:
#     def __init__(self, celsius):
#         self.celsius = celsius
#         self.to_farenhite()
        

#     def to_farenhite(self):
#         farenhite = (self.celsius * 9 / 5) + 32
#         print(farenhite)

#     @staticmethod
#     def is_freezing(temp):
#         return temp <= 0

# t = Temperature(32)
# print(Temperature.is_freezing(-5))

"""Create a BankAccount class.

Requirements:

Instance variables:
account_holder
private __balance
Methods:
deposit(amount)
withdraw(amount)
get_balance()

Rules:

Deposit must be greater than 0.
Withdrawal must be greater than 0.
Withdrawal cannot exceed the balance.
The balance should not be directly accessible from outside the class.
"""

# class BankAccount:
#     def __init__(self, account_holder):
#         self.acc_holder = account_holder
#         self.__balance = 0

#     def deposit(self):
#         amount = int(input("Enter the amount: "))
#         if amount > 0:
#             self.__balance = self.__balance + amount
#             print("Transaction Successful")
#         else:
#             print("Invalid Amount")

#     def withdraw(self):
#         amount = int(input("Enter the amount: "))
#         if amount > 0:
#             if amount <= self.__balance:
#                 self.__balance = self.__balance - amount
#                 print("Transaction Successful")
#             else:
#                 print("Invalid Amount")
#         else:
#             print("Invalid Amount")

#     def get_balance(self):
#          print(self.__balance)


# acc = BankAccount("Hussain")
# acc.get_balance()

# class Teacher:
#     def __init__(self, teacher, subject):
#         self.subject = subject
#         self.teacher = teacher

#     def get_details(self):
#         return "{} ({})".format(self.teacher, self.subject)

# class Department:
#     def __init__(self,dept_name, head_teacher):
#         self.dept_name = dept_name
#         self.head_teacher = head_teacher
#         self.teachers = []

#     def add_teacher(self, teacher):
#         self.teachers.append(teacher)

#     def display_department(self):
#         print("Department Name: ",self.dept_name)
#         print("Head Teacher: ",self.head_teacher.get_details())
#         print("Teachers:")
#         for t in self.teachers:
#             print("-", t.get_details())


# teacher1 = Teacher("Prof. Ali", "Mathematics")
# print(teacher1.get_details())
# teacher2 = Teacher("Prof. Ahmed", "English")
# dept = Department("Computer Science", teacher1)
# dept.add_teacher(teacher1)
# dept.display_department()

""" Practise Problems"""

# class University:
#     def __init__(self, uni_name):
#         self.uni_name = uni_name
#         self.departments = []

#     def add_department(self, department):
#         self.departments.append(department)

#     def display_university(self):
#         print(self.uni_name)
#         for dept in self.departments:
#             dept.display_department()



# class Student:
#     def __init__(self, name, student_id, marks):
#         self.name = name
#         self.student_id = student_id
#         self.__marks = marks

#     def get_marks(self):
#         return self.__marks

#     def update_marks(self, marks):
#         self.__marks = marks    

#     def display_info(self):
#         return "{} ({}) {}".format(self.student_id, self.name, self.get_marks())

# class Teacher:

#     teacher_count = 1
    
#     def __init__(self, name, subject):
#         self.name = name
#         self.subject = subject
#         Teacher.teacher_count += 1

#     def get_details(self):
#         return "{} ({})".format(self.name, self.subject)

# class Department:
#     def __init__(self, dept_name, head_teacher):
#         self.dept_name = dept_name
#         self.head_teacher = head_teacher
#         self.teachers = []
#         self.students = []

#     def add_teacher(self, teachers):
#         self.teachers.append(teachers)

#     def add_student(self, students):
#         self.students.append(students)

#     def display_department(self):
#         print("Department:", self.dept_name)
#         print("Head Teacher:", self.head_teacher.get_details())
#         print("Teachers:")
#         for teacher in self.teachers:
#             print(" -", teacher.get_details())

#         print("Students:")
#         for student in self.students:
#             print(" -", student.display_info())

        

# uni = University("University of Karachi")

# teacher1 = Teacher("Prof. Ali", "Mathematics")
# teacher2 = Teacher("Prof. Ahmed", "Programming")

# dept = Department("Computer Science", teacher1)

# student1 = Student("Hussain", 101, 85)
# student2 = Student("Umer", 102, 90)

# dept.add_teacher(teacher2)

# dept.add_student(student1)
# dept.add_student(student2)

# uni.add_department(dept)

# uni.display_university()