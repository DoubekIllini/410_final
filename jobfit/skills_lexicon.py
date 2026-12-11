"""Curated skill lexicon: canonical skill name, aliases, and a "family" group.

Format of each line:   group | Canonical Name | alias, alias, ...
  * Aliases are matched case-insensitively on word boundaries, except aliases wrapped in
    backticks (`Go`, `R`, `C`), which are matched case-sensitively because their lowercase
    forms are ordinary English words.
  * The canonical name is always an alias of itself.
  * Skills that share a group are treated as *related* in the gap report (e.g. a resume
    with GCP is "related" to a posting asking for AWS, rather than simply "missing").
    Groups ending in "*" are "loose" groups: membership is used for display only, never to
    mark skills as related (e.g. two unrelated programming languages).
"""
from __future__ import annotations

RAW = r"""
lang* | Python | python, python3
lang* | Java | java, java se, java ee, j2ee
lang* | JavaScript | javascript, java script, js, es6, ecmascript
lang* | TypeScript | typescript, ts
lang* | C++ | c++, cpp
lang* | C# | c#, csharp, c sharp
lang* | C | `C`, c programming, ansi c, embedded c
lang* | Go | golang, go language, go programming, `Go`
lang* | Rust | rust, rustlang
lang* | Ruby | ruby
lang* | PHP | php
lang* | Swift | `Swift`, swiftui
lang* | Kotlin | kotlin
lang* | Scala | scala
lang* | R | `R`, r programming, rstudio, r studio
lang* | MATLAB | matlab, simulink
lang* | SQL | sql, t-sql, tsql, pl/sql, plsql, structured query language, relational database, relational databases, rdbms
lang* | Bash | bash, shell scripting, shell script, unix shell, zsh
lang* | PowerShell | powershell
lang* | Perl | perl
lang* | Dart | dart
lang* | Objective-C | objective-c, objective c
lang* | Verilog/VHDL | verilog, vhdl, systemverilog
lang* | Assembly Language | assembly language, x86 assembly, arm assembly
lang* | SAS | `SAS`, sas programming, sas enterprise
lang* | HTML | html, html5
lang* | CSS | css, css3, scss, sass, tailwind, tailwind css, bootstrap
frontend | Frontend Development | frontend, front-end, front end, frontend development, front-end development, client-side, ui development
frontend | React | `React`, react.js, reactjs, react js, next.js, nextjs
frontend | Angular | angular, angularjs, angular.js
frontend | Vue | vue, vue.js, vuejs, nuxt
frontend | Svelte | svelte, sveltekit
frontend | jQuery | jquery
frontend | Redux | redux
mobile | React Native | react native
mobile | Flutter | flutter
mobile | iOS Development | ios, ios development, xcode, uikit, cocoa touch
mobile | Android Development | android, android sdk, android studio, jetpack compose
backend_js | Node.js | node.js, nodejs, node js, `Node`
backend_js | Express.js | express.js, expressjs
backend_py | Django | django
backend_py | Flask | flask
backend_py | FastAPI | fastapi, fast api
backend_jvm | Spring Boot | spring boot, springboot, spring framework, spring mvc
backend_net | .NET | .net, dotnet, asp.net, .net core, entity framework
backend_rb | Ruby on Rails | `Rails`, ruby on rails, ror
backend_php | Laravel | laravel
api | Backend Development | backend, back-end, back end, backend development, back-end development, server-side, backend services, backend service development
api | REST APIs | restful, rest api, rest apis, restful api, restful apis, restful services, restful web services, web services
api | GraphQL | graphql
api | gRPC | grpc, protobuf, protocol buffers
api | Microservices | microservices, microservice, micro-services, service-oriented architecture, soa
sqldb | PostgreSQL | postgresql, postgres, psql
sqldb | MySQL | mysql, mariadb
sqldb | SQL Server | sql server, mssql, ms sql
sqldb | Oracle Database | oracle database, oracle db, oracle sql
sqldb | SQLite | sqlite
nosql | MongoDB | mongodb, mongo, mongoose
nosql | Redis | redis
nosql | DynamoDB | dynamodb, dynamo db
nosql | Cassandra | cassandra
nosql | Elasticsearch | elasticsearch, elastic search, opensearch, elk stack, kibana
nosql | Neo4j | neo4j, graph database
nosql | Firebase | firebase, firestore
cloud | AWS | aws, amazon web services, ec2, s3, lambda, aws lambda, cloudformation, sagemaker
cloud | Google Cloud | gcp, google cloud, google cloud platform, bigquery, cloud run
cloud | Azure | azure, microsoft azure, azure devops
containers | Docker | docker, dockerfile, containerization, containers, containerized
containers | Kubernetes | kubernetes, k8s, openshift, eks, aks, gke
iac | Terraform | terraform
iac | Ansible | ansible
cicd | DevOps / SRE | devops, site reliability, site reliability engineering, sre
cicd | CI/CD | ci/cd, cicd, continuous integration, continuous delivery, continuous deployment
cicd | Jenkins | jenkins
cicd | GitHub Actions | github actions
cicd | GitLab CI | gitlab ci, gitlab
cicd | CircleCI | circleci
vcs | Git | git, github, bitbucket, version control
os | Linux | linux, unix, ubuntu, red hat, rhel, centos
monitoring | Observability | prometheus, grafana, datadog, splunk, new relic, observability
messaging | Kafka | kafka, apache kafka
messaging | RabbitMQ | rabbitmq, message queue, message queues, sqs, pub/sub
bigdata | Spark | `Spark`, apache spark, pyspark, spark sql
bigdata | Hadoop | hadoop, hdfs, hive, mapreduce
bigdata | Databricks | databricks, delta lake
bigdata | Snowflake | snowflake
bigdata | Redshift | redshift
dataeng | Airflow | airflow, apache airflow
dataeng | dbt | `dbt`, data build tool
dataeng | ETL | etl, elt, data pipeline, data pipelines, etl pipelines
dataeng | Data Warehousing | data warehouse, data warehousing, data modeling, dimensional modeling, star schema
pydata | pandas | pandas
pydata | NumPy | numpy
pydata | SciPy | scipy
pydata | Jupyter | jupyter, jupyter notebook, jupyter notebooks, ipython
ml | Machine Learning | machine learning, ml, ml models, machine learning models, predictive modeling, predictive models
ml | Deep Learning | deep learning, neural network, neural networks, cnn, cnns, rnn, lstm
ml | NLP | nlp, natural language processing, text mining, text analytics
ml | Computer Vision | computer vision, image processing, opencv, object detection, image recognition
ml | LLMs | llm, llms, large language model, large language models, generative ai, genai, gpt, prompt engineering, rag, retrieval augmented generation, langchain
ml | Reinforcement Learning | reinforcement learning
ml | Recommender Systems | recommender systems, recommendation systems, recommender system, recommendation engine
ml | Information Retrieval | information retrieval, search ranking, learning to rank, bm25
mlfw | PyTorch | pytorch, torch
mlfw | TensorFlow | tensorflow, keras
mlfw | scikit-learn | scikit-learn, scikit learn, sklearn
mlfw | Hugging Face | hugging face, huggingface, transformers
mlfw | XGBoost | xgboost, lightgbm, catboost
mlops | MLOps | mlops, mlflow, kubeflow, model deployment
stats | Statistics | statistics, statistical analysis, statistical modeling, regression, hypothesis testing, probability
stats | A/B Testing | a/b testing, a/b tests, ab testing, experimentation, experiment design
bi | Tableau | tableau
bi | Power BI | power bi, powerbi
bi | Looker | looker, looker studio, google data studio
bi | Data Visualization | data visualization, data visualisation, dashboards, dashboarding, matplotlib, seaborn, plotly, d3.js, d3
office | Excel | `Excel`, microsoft excel, ms excel, vlookup, pivot tables, pivot table, spreadsheets
office | VBA | vba, macros
office | Microsoft Office | microsoft office, ms office, office 365, microsoft 365, powerpoint, microsoft word, ms word
office | Google Sheets | google sheets, google workspace, g suite
analytics | Google Analytics | google analytics, ga4, google tag manager
analytics | Data Analysis | data analysis, data analytics, quantitative analysis
testing | Unit Testing | unit testing, unit tests, pytest, junit, jest, mocha, tdd, test-driven development
testing | Test Automation | test automation, automated testing, selenium, cypress, playwright, qa automation
testing | Manual QA | manual testing, quality assurance, regression testing, test cases, test plans
security | Cybersecurity | cybersecurity, cyber security, information security, infosec, network security
security | SIEM | siem, security information and event management, soc, security operations
security | Penetration Testing | penetration testing, pen testing, pentesting, vulnerability assessment, vulnerability management, ethical hacking
security | IAM | iam, identity and access management, oauth, saml, sso, active directory
security | Security Frameworks | nist, iso 27001, soc 2, soc2, hipaa, pci, pci dss, gdpr
net | Computer Networking | tcp/ip, dns, dhcp, network routing, firewalls, vpn, computer networking, network administration
cs | Data Structures & Algorithms | data structures, algorithms, data structures and algorithms
cs | Object-Oriented Programming | object-oriented, object oriented, oop, object-oriented programming, object oriented design
cs | Distributed Systems | distributed systems, distributed computing, scalability, high availability
cs | System Design | system design, software architecture, design patterns
cs | Operating Systems | operating systems, multithreading, concurrency, multi-threaded
embedded | Embedded Systems | embedded systems, embedded software, firmware, microcontrollers, microcontroller, rtos, arduino, raspberry pi
embedded | PCB / Hardware | pcb, pcb design, circuit design, oscilloscope, fpga
design | Figma | figma, figjam
design | Sketch | `Sketch`
design | Adobe Creative Suite | adobe creative suite, adobe creative cloud, photoshop, illustrator, indesign, after effects, premiere pro, adobe xd
design | UX Research | ux research, user research, usability testing, user interviews, user testing
design | Wireframing & Prototyping | wireframing, wireframes, prototyping, prototypes, mockups, user flows
design | UI/UX Design | ui/ux, ux/ui, user experience, user interface, ux design, ui design, interaction design, design systems
design | Accessibility | accessibility, wcag, a11y, section 508
cad | CAD | cad, autocad, solidworks, catia, creo, fusion 360, revit
cad | FEA / Simulation | fea, finite element, finite element analysis, ansys, cfd
pm | Agile / Scrum | agile, scrum, kanban, sprint planning, agile methodologies
pm | Jira | jira, confluence
pm | Product Management | product management, product roadmap, roadmaps, product strategy, product requirements, prd, prds, go-to-market
pm | Project Management | project management, pmp, project planning, stakeholder management
ba | Requirements Gathering | requirements gathering, business requirements, user stories, use cases, process mapping, business process
crm | Salesforce | salesforce, sfdc
crm | HubSpot | hubspot
crm | CRM | crm, customer relationship management
erp | ERP | erp, `SAP`, oracle erp, netsuite, `Workday`
fin | Accounting | accounting, gaap, general ledger, accounts payable, accounts receivable, reconciliation, reconciliations, journal entries, month-end close
fin | QuickBooks | quickbooks
fin | Financial Modeling | financial modeling, financial analysis, forecasting, budgeting, fp&a, valuation
mkt | Digital Marketing | digital marketing, seo, sem, ppc, social media marketing, email marketing, content marketing, google ads, paid media
mkt | Social Media | social media, instagram, tiktok, facebook ads, linkedin ads
mkt | Copywriting | copywriting, content writing, content creation, blogging
health | Clinical Care | patient care, nursing, clinical, bls, acls, vital signs, electronic medical records, emr, ehr
sales | Sales & Business Development | business development, lead generation, cold calling, sales quota, quotas, account management, b2b sales, sales experience, inside sales, outside sales, selling
service | Customer Service | customer service, customer support, client service, call center, help desk
"""

# Extra camelCase words that should never be split when repairing run-together text.
EXTRA_PROTECTED_WORDS = {
    "javascript", "typescript", "postgresql", "github", "gitlab", "pytorch", "devops",
    "mongodb", "tensorflow", "powerpoint", "linkedin", "sharepoint", "quickbooks",
    "wordpress", "powershell", "bigquery", "dataframe", "dataframes", "jetbrains",
    "solidworks", "autocad", "hubspot", "salesforce", "onedrive", "youtube", "fastapi",
    "langchain", "pagerduty", "cloudformation", "dynamodb", "graphql", "netsuite",
    "servicenow", "openshift", "sagemaker", "elasticsearch", "jupyterlab", "mysql",
    "nosql", "numpy", "scipy", "matplotlib", "swiftui", "xcode", "visualstudio",
    "microstrategy", "workday", "dotnet", "openai", "chatgpt", "iphone", "ipad", "macos",
    "playwright", "circleci", "rabbitmq", "datadog", "newrelic", "lightgbm", "catboost",
    "xgboost", "sqlalchemy", "kubeflow", "mlflow", "figjam", "photoshop", "indesign", "adobexd",
}


def parse_lexicon(raw: str = RAW) -> list[dict]:
    entries = []
    for line in raw.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        group, canonical, aliases = (part.strip() for part in line.split("|"))
        loose = group.endswith("*")
        group = group.rstrip("*")
        alias_list = [a.strip() for a in aliases.split(",") if a.strip()]
        ci, cs = [], []
        for a in alias_list:
            if a.startswith("`") and a.endswith("`"):
                cs.append(a.strip("`"))
            else:
                ci.append(a.lower())
        if canonical.lower() not in ci and canonical not in cs and len(canonical) > 2:
            ci.append(canonical.lower())
        entries.append({
            "name": canonical,
            "group": group,
            "loose_group": loose,
            "aliases": ci,
            "case_sensitive_aliases": cs,
        })
    return entries


LEXICON = parse_lexicon()


def protected_words() -> set[str]:
    """Lower-cased single words with internal capitals (JavaScript, PowerPoint, ...)."""
    words = set(EXTRA_PROTECTED_WORDS)
    for entry in LEXICON:
        for alias in entry["aliases"] + [a.lower() for a in entry["case_sensitive_aliases"]]:
            for w in alias.replace(".", " ").split():
                if w.isalpha():
                    words.add(w)
    return words


# Umbrella skills that are implied by having a more specific one. A posting asking for
# "Data Analysis" is satisfied by a resume listing pandas or SQL, even without the phrase.
IMPLIED_BY: dict[str, set[str]] = {
    "Data Analysis": {"pandas", "SQL", "Statistics", "Excel", "Tableau", "Power BI", "R", "Data Visualization", "Looker"},
    "Machine Learning": {"scikit-learn", "PyTorch", "TensorFlow", "XGBoost", "Deep Learning", "NLP", "Computer Vision",
                         "Hugging Face", "Recommender Systems", "LLMs"},
    "Deep Learning": {"PyTorch", "TensorFlow", "Hugging Face"},
    "Statistics": {"A/B Testing"},
    "SQL": {"PostgreSQL", "MySQL", "SQL Server", "SQLite", "Oracle Database", "Snowflake", "Redshift"},
    "Backend Development": {"Flask", "Django", "FastAPI", "Spring Boot", "Node.js", "Express.js", ".NET", "Ruby on Rails",
                            "Laravel", "REST APIs", "GraphQL", "gRPC", "Microservices"},
    "Frontend Development": {"React", "Angular", "Vue", "Svelte", "jQuery", "Redux"},
    "HTML": {"React", "Angular", "Vue", "Svelte"},
    "JavaScript": {"React", "Angular", "Vue", "Node.js", "TypeScript", "jQuery", "Express.js"},
    "CI/CD": {"GitHub Actions", "Jenkins", "GitLab CI", "CircleCI"},
    "Data Visualization": {"Tableau", "Power BI", "Looker"},
    "UI/UX Design": {"Figma", "Sketch", "Wireframing & Prototyping", "UX Research"},
    "CRM": {"Salesforce", "HubSpot"},
    "Microsoft Office": {"Excel", "VBA"},
    "Digital Marketing": {"Social Media", "Google Analytics"},
    "Accounting": {"QuickBooks"},
    "Cybersecurity": {"SIEM", "Penetration Testing", "IAM", "Security Frameworks"},
    "ETL": {"Airflow", "dbt"},
    "Unit Testing": {"Test Automation"},
}
