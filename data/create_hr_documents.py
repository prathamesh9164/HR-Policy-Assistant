
from pathlib import Path

# Project dataset directory
DATA_DIR = Path(__file__).parent

hr_documents = {

    "Employee_Handbook.txt": """
TECHNOVA SOLUTIONS
EMPLOYEE HANDBOOK

1. ORGANIZATION OVERVIEW

TechNova Solutions is a fictional IT services and consulting
organization with approximately 500 employees.

The company operates from Monday to Friday.
Standard working hours are 9:00 AM to 6:00 PM.

2. EMPLOYEE CATEGORIES

The organization employs full-time and contractual employees.
Employee benefits and policy eligibility depend on the
employment category and applicable policy provisions.

3. ONBOARDING

New employees must complete the onboarding process,
submit required documents and attend orientation sessions.

Employees must familiarize themselves with company policies
and workplace procedures.

4. WORKPLACE EXPECTATIONS

Employees are expected to maintain professionalism,
follow organizational policies and protect company information.

5. WORKING MODEL

TechNova follows a hybrid working arrangement.
Employees are generally required to work three days
from the office and two days remotely each week,
subject to role eligibility and manager approval.

6. POLICY COMPLIANCE

Employees must comply with all applicable organizational
policies. Policy-related questions should be directed
to the HR department.
""",

    "Leave_Policy.txt": """
TECHNOVA SOLUTIONS
LEAVE POLICY

1. CASUAL LEAVE

Eligible employees receive 12 casual leave days per calendar year.
Casual leave is intended for personal and urgent requirements.
Employees should submit leave requests through the HR system
and obtain manager approval.

2. SICK LEAVE

Eligible employees receive 10 sick leave days per calendar year.
Employees should inform their reporting manager when unable
to attend work due to illness.

For extended medical absence, supporting medical documents
may be requested by HR.

3. EARNED LEAVE

Eligible employees receive 15 earned leave days per calendar year.
Earned leave should generally be requested in advance.
Approval depends on workload and manager availability.

4. MATERNITY LEAVE

Eligible employees are entitled to maternity leave of
26 weeks, subject to applicable eligibility requirements
and governing employment regulations.

5. PATERNITY LEAVE

Eligible employees receive 10 working days of paternity leave.
Employees should coordinate leave dates with their manager.

6. LEAVE APPLICATION

Employees must submit leave requests through the designated
HR system. Leave approval is subject to organizational
procedures and applicable eligibility conditions.

7. LEAVE BALANCE

Employees can check their available leave balance through
the HR system or by contacting the HR department.
""",

    "Attendance_Policy.txt": """
TECHNOVA SOLUTIONS
ATTENDANCE POLICY

1. STANDARD WORKING HOURS

The standard working schedule is Monday to Friday,
from 9:00 AM to 6:00 PM.

Employees are expected to complete their scheduled
working hours.

2. GRACE PERIOD

The organization provides a 15-minute grace period.
Employees arriving after 9:15 AM are considered late.

3. LATE ARRIVAL

Employees who expect to arrive late should inform
their reporting manager as early as possible.

Repeated late arrivals may be reviewed by HR.

4. HALF-DAY ABSENCE

An absence exceeding four working hours may be
classified as a half-day absence, subject to
manager and HR review.

5. OVERTIME

Overtime work requires prior approval from the
reporting manager.

Employees must record approved overtime according
to the organization's attendance procedures.

6. ATTENDANCE RECORDS

Employees are responsible for maintaining accurate
attendance records through the designated system.

Attendance discrepancies should be reported to HR.
""",

    "Work_From_Home_Policy.txt": """
TECHNOVA SOLUTIONS
WORK FROM HOME POLICY

1. HYBRID WORKING ARRANGEMENT

TechNova follows a hybrid working model.
The standard arrangement consists of three office
working days and two remote working days per week.

2. ELIGIBILITY

Work-from-home eligibility depends on the employee's
role, responsibilities and operational requirements.

3. APPROVAL

Employees must obtain approval from their reporting
manager for their remote working arrangement.

Extended work-from-home arrangements require
additional HR approval.

4. AVAILABILITY

Employees working remotely must remain reachable
during their scheduled working hours.

Employees must attend scheduled meetings and
complete assigned responsibilities.

5. DATA SECURITY

Employees must use approved devices and secure
company systems while working remotely.

Confidential company information must not be
shared through unauthorized channels.

6. OFFICE ATTENDANCE

Employees must follow their assigned office
attendance schedule unless an alternative
arrangement has been approved.
""",

    "Employee_Benefits.txt": """
TECHNOVA SOLUTIONS
EMPLOYEE BENEFITS POLICY

1. GROUP HEALTH INSURANCE

Eligible employees receive group health insurance
coverage of up to INR 5,00,000.

Coverage is subject to the terms, conditions
and exclusions of the insurance policy.

2. INTERNET REIMBURSEMENT

Eligible employees working under the approved
hybrid arrangement can claim internet expenses
up to INR 1,000 per month.

Claims must include valid supporting bills.

3. LEARNING AND CERTIFICATION

Eligible employees can receive an annual learning
and certification allowance of INR 10,000.

The training or certification must be relevant
to the employee's professional development
and subject to approval.

4. EMPLOYEE ASSISTANCE PROGRAM

The organization provides an Employee Assistance
Program to eligible employees.

Employees can contact HR for program details.

5. BENEFIT ELIGIBILITY

Benefits depend on employment category and
the applicable organizational policy.

6. REIMBURSEMENT PROCESS

Employees must submit reimbursement claims
through the designated HR process with
the required supporting documents.
""",

    "Code_of_Conduct.txt": """
TECHNOVA SOLUTIONS
EMPLOYEE CODE OF CONDUCT

1. PROFESSIONAL BEHAVIOUR

Employees must maintain professional conduct
and treat colleagues, customers and business
partners with respect.

2. WORKPLACE RESPECT

Harassment, discrimination, bullying and
unprofessional behaviour are not acceptable.

Employees should report workplace concerns
through the appropriate organizational channels.

3. CONFIDENTIALITY

Employees must protect confidential company
information, customer information and business data.

Confidential information must not be disclosed
to unauthorized individuals.

4. INFORMATION SECURITY

Employees must follow organizational security
guidelines and use approved software and devices.

Company credentials must not be shared.

5. CONFLICT OF INTEREST

Employees must disclose potential conflicts
of interest to their reporting manager or HR.

6. POLICY VIOLATIONS

Reported violations may be reviewed by HR
and addressed according to organizational
disciplinary procedures.

7. EMPLOYEE RESPONSIBILITY

Every employee is responsible for understanding
and following the organization's code of conduct.
"""
}


def create_documents():

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for filename, content in hr_documents.items():

        file_path = DATA_DIR / filename

        file_path.write_text(
            content.strip(),
            encoding="utf-8"
        )

        print(f"Created: {filename}")

    print("\nDataset creation completed.")
    print(f"Total documents: {len(hr_documents)}")


if __name__ == "__main__":
    create_documents()
