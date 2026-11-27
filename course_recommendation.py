from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# 10 technical course catalogue
courses = [
    {
        "name": "Python Programming",
        "description": "Learn Python programming, variables, loops, functions, data structures and problem solving."
    },

    {
        "name": "Data Science",
        "description": "Learn data analysis, statistics, data visualization, Python and extracting insights from data."
    },

    {
        "name": "Machine Learning",
        "description": "Study machine learning algorithms, model training, prediction, classification and Python."
    },
    
    {
        "name": "Web Development",
        "description": "Build websites using HTML, CSS, JavaScript, frontend development and backend basics."
    },

    {
        "name": "Artificial Intelligence",
        "description": "Explore artificial intelligence, intelligent systems, neural networks, automation and AI applications."
    },

    {
        "name": "Cyber Security",
        "description": "Learn network security, ethical hacking, cyber attacks, digital safety and information protection."
    },

    {
        "name": "Cloud Computing",
        "description": "Understand cloud services, virtual machines, cloud storage, deployment and scalable applications."
    },

    {
        "name": "Android App Development",
        "description": "Create mobile applications, Android apps, user interfaces and app development projects."
    },

    {
        "name": "Database Management",
        "description": "Learn SQL, database design, tables, queries, data storage and database management systems."
    },

    {
        "name": "Digital Marketing",
        "description": "Learn SEO, social media marketing, online advertising, content strategy and website promotion."
    },
]


def build_course_vectors():

    """Convert course descriptions into TF-IDF numerical vectors."""

    course_texts = [
        course["name"] + " " + course["description"] for course in courses
    ]

    vectorizer = TfidfVectorizer(stop_words="english")
    course_vectors = vectorizer.fit_transform(course_texts)

    return vectorizer, course_vectors


def recommend_courses(user_query, vectorizer, course_vectors, top_n=3):

    """Find the top courses most similar to the user's query."""
    
    query_vector = vectorizer.transform([user_query])
    scores = cosine_similarity(query_vector, course_vectors).flatten()
    ranked_indexes = scores.argsort()[::-1][:top_n]

    return [(courses[i], scores[i]) for i in ranked_indexes], scores


def main():
    

    vectorizer, course_vectors = build_course_vectors()

    print(f"\nTotal courses in catalogue: {len(courses)}")
    print(f"TF-IDF vocabulary size: {len(vectorizer.get_feature_names_out())}")
    print(f"Course vector matrix shape: {course_vectors.shape}")


    while True:
        user_query = input("\nEnter your interests or learning goal: ").strip()

        if user_query.lower() in {"exit", "quit"}:
            print("\nThank you for using the Course Recommendation System!")
            break

        if not user_query:
            print("Please enter your interests first.")
            continue

        recommendations, scores = recommend_courses(
            user_query, vectorizer, course_vectors
        )

        if scores.max() == 0:
            print("\nNo matching course terms were found.")
            print("Try keywords such as Python, AI, web development or database.")
            continue

        print("\nTOP 3 RECOMMENDED COURSES")
        print("-" * 60)

        for rank, (course, score) in enumerate(recommendations, start=1):
            print(f"\n{rank}. {course['name']}")
            print(f"   Similarity Score: {score:.4f} ({score * 100:.2f}%)")
            print(f"   Description: {course['description']}")


if __name__ == "__main__":
    main()