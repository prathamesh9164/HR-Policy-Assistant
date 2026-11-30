# Basic RAG vs. Hybrid RAG — Evaluation Report

## Summary Metrics (10 HR Policy Questions)

| Metric | Basic RAG (ChromaDB) | Hybrid RAG (BM25 + ChromaDB) |
| :--- | :---: | :---: |
| **Retrieval Source Hit Rate** | 10/10 (100%) | 10/10 (100%) |
| **Average Response Time (s)** | 0.63s | 0.71s |

## Question-by-Question Comparison

| # | Question | Expected Source | Basic RAG Sources | Basic Time | Hybrid RAG Sources | Hybrid Time |
| :---: | :--- | :--- | :--- | :---: | :--- | :---: |
| 1 | How many casual leave days can an employee take annually? | `Leave_Policy.txt` | Leave_Policy.txt, Leave_Policy.txt, Leave_Policy.txt (Yes) | 0.85s | Leave_Policy.txt, Leave_Policy.txt, Leave_Policy.txt (Yes) | 0.93s |
| 2 | What is the grace period for late arrival and after what time is an employee marked late? | `Attendance_Policy.txt` | Attendance_Policy.txt, Attendance_Policy.txt, Leave_Policy.txt (Yes) | 0.64s | Attendance_Policy.txt, Code_of_Conduct.txt, Attendance_Policy.txt (Yes) | 0.4s |
| 3 | When is an absence classified as a half-day absence? | `Attendance_Policy.txt` | Attendance_Policy.txt, Leave_Policy.txt, Leave_Policy.txt (Yes) | 0.37s | Attendance_Policy.txt, Attendance_Policy.txt, Leave_Policy.txt (Yes) | 0.81s |
| 4 | What is the group health insurance coverage amount for eligible employees? | `Employee_Benefits.txt` | Employee_Benefits.txt, Employee_Benefits.txt, Employee_Benefits.txt (Yes) | 0.52s | Employee_Benefits.txt, Employee_Benefits.txt, Code_of_Conduct.txt (Yes) | 0.9s |
| 5 | How much can employees claim for monthly internet reimbursement under the hybrid arrangement? | `Employee_Benefits.txt` | Employee_Benefits.txt, Work_From_Home_Policy.txt, Employee_Benefits.txt (Yes) | 0.75s | Employee_Benefits.txt, Employee_Benefits.txt, Employee_Benefits.txt (Yes) | 0.74s |
| 6 | What is the annual learning and certification allowance? | `Employee_Benefits.txt` | Employee_Benefits.txt, Employee_Benefits.txt, Leave_Policy.txt (Yes) | 0.3s | Employee_Benefits.txt, Code_of_Conduct.txt, Employee_Benefits.txt (Yes) | 0.53s |
| 7 | How many weeks of maternity leave are eligible employees entitled to? | `Leave_Policy.txt` | Leave_Policy.txt, Leave_Policy.txt, Leave_Policy.txt (Yes) | 0.48s | Leave_Policy.txt, Leave_Policy.txt, Leave_Policy.txt (Yes) | 0.68s |
| 8 | What is the standard hybrid working schedule for office and remote days? | `Work_From_Home_Policy.txt` | Work_From_Home_Policy.txt, Employee_Handbook.txt, Attendance_Policy.txt (Yes) | 0.91s | Work_From_Home_Policy.txt, Employee_Handbook.txt, Work_From_Home_Policy.txt (Yes) | 0.54s |
| 9 | Are employees allowed to share company credentials or disclose confidential data? | `Code_of_Conduct.txt` | Code_of_Conduct.txt, Work_From_Home_Policy.txt, Work_From_Home_Policy.txt (Yes) | 0.93s | Code_of_Conduct.txt, Employee_Benefits.txt, Work_From_Home_Policy.txt (Yes) | 0.74s |
| 10 | What employee categories does TechNova Solutions employ and how many employees does it have? | `Employee_Handbook.txt` | Employee_Handbook.txt, Employee_Benefits.txt, Work_From_Home_Policy.txt (Yes) | 0.6s | Employee_Handbook.txt, Code_of_Conduct.txt, Employee_Benefits.txt (Yes) | 0.87s |

## Detailed Answers

### Q1: How many casual leave days can an employee take annually?
- **Expected Fact**: 12 casual leave days per calendar year (`Leave_Policy.txt`)
- **Basic RAG (0.85s)**: An employee is entitled to **12 casual leave days per calendar year**.
- **Hybrid RAG (0.93s)**: Employees are entitled to **12 casual leave days per calendar year** (subject to eligibility).

### Q2: What is the grace period for late arrival and after what time is an employee marked late?
- **Expected Fact**: 15-minute grace period; arriving after 9:15 AM is considered late (`Attendance_Policy.txt`)
- **Basic RAG (0.64s)**: The grace period for late arrival is **15 minutes**.  
Employees are marked late if they arrive **after 9:15 AM**.
- **Hybrid RAG (0.4s)**: The grace period for late arrival is **15 minutes**.  
An employee is marked late if they arrive **after 9:15 AM**.

### Q3: When is an absence classified as a half-day absence?
- **Expected Fact**: Absence exceeding four working hours, subject to manager and HR review (`Attendance_Policy.txt`)
- **Basic RAG (0.37s)**: An absence is classified as a half‑day when it **exceeds four working hours** and is then subject to review by the employee’s manager and HR.
- **Hybrid RAG (0.81s)**: An absence is classified as a half‑day when it exceeds **four working hours**. This classification is subject to review by the employee’s manager and HR.

### Q4: What is the group health insurance coverage amount for eligible employees?
- **Expected Fact**: Up to INR 5,00,000 (`Employee_Benefits.txt`)
- **Basic RAG (0.52s)**: The group health insurance coverage for eligible employees is up to **INR 5,00,000**.
- **Hybrid RAG (0.9s)**: The group health insurance coverage for eligible employees is up to **INR 5,00,000**.

### Q5: How much can employees claim for monthly internet reimbursement under the hybrid arrangement?
- **Expected Fact**: Up to INR 1,000 per month with valid supporting bills (`Employee_Benefits.txt`)
- **Basic RAG (0.75s)**: Employees can claim up to **INR 1,000 per month** for internet expenses when they are working under an approved hybrid arrangement. This amount is available only to employees who meet the eligibility criteria for the hybrid work model.
- **Hybrid RAG (0.74s)**: Employees can claim up to **INR 1,000 per month** for internet expenses under the approved hybrid arrangement.

### Q6: What is the annual learning and certification allowance?
- **Expected Fact**: INR 10,000 per year for relevant training/certification subject to approval (`Employee_Benefits.txt`)
- **Basic RAG (0.3s)**: The annual learning and certification allowance is **INR 10,000** for eligible employees.
- **Hybrid RAG (0.53s)**: The annual learning and certification allowance is **INR 10,000** for eligible employees.

### Q7: How many weeks of maternity leave are eligible employees entitled to?
- **Expected Fact**: 26 weeks of maternity leave (`Leave_Policy.txt`)
- **Basic RAG (0.48s)**: Eligible employees are entitled to **26 weeks of maternity leave** (subject to the applicable eligibility requirements and governing employment regulations).
- **Hybrid RAG (0.68s)**: Eligible employees are entitled to **26 weeks of maternity leave** (subject to the applicable eligibility requirements and governing employment regulations).

### Q8: What is the standard hybrid working schedule for office and remote days?
- **Expected Fact**: 3 office working days and 2 remote working days per week (`Work_From_Home_Policy.txt`)
- **Basic RAG (0.91s)**: The standard hybrid working schedule at TechNova Solutions is **three days in the office and two days working remotely each week**. This arrangement applies to employees who meet the role‑eligibility criteria and have received approval from their reporting manager.
- **Hybrid RAG (0.54s)**: The standard hybrid working schedule at TechNova Solutions is **three days in the office and two days working remotely each week**.

### Q9: Are employees allowed to share company credentials or disclose confidential data?
- **Expected Fact**: No; company credentials must not be shared and confidential info must not be disclosed (`Code_of_Conduct.txt`)
- **Basic RAG (0.93s)**: **Answer**

No.  
- **Company credentials** may **not** be shared under any circumstances.  
- **Confidential company information** must **not** be disclosed to unauthorized individuals or through unauthorized channels.  

These rules apply to all employees, whether working in‑office or remotely, and are part of the confidentiality and information‑security policies.
- **Hybrid RAG (0.74s)**: No.  
- **Company credentials** must not be shared (Information Security section).  
- **Confidential data** (company, customer, or business information) may not be disclosed to unauthorized individuals (Confidentiality section).

### Q10: What employee categories does TechNova Solutions employ and how many employees does it have?
- **Expected Fact**: Full-time and contractual employees; approximately 500 employees (`Employee_Handbook.txt`)
- **Basic RAG (0.6s)**: TechNova Solutions employs **full‑time** and **contractual** employees.  
The company has **approximately 500 employees**.
- **Hybrid RAG (0.87s)**: TechNova Solutions employs **full‑time** and **contractual** employees, and the company has **approximately 500 employees**.
