from recommender import (
    recommend_by_movie,
    recommend_for_user,
    recommend_by_svd,
    recommend_hybrid,
    generate_candidates
)


print("=" * 40)
print("🎬 CineMatch")
print("=" * 40)


while True:

    print("\n1. Recommend movies by movie")
    print("2. Recommend movies for user")
    print("3. SVD recommendations")
    print("4. Hybrid recommendations")
    print("5. Generate candidates")
    print("6. Exit")

    choice = input("\nChoose an option: ")


    # ======================================
    # CONTENT-BASED
    # ======================================

    if choice == "1":

        movie = input(
            "\nEnter a movie name: "
        )

        recommend_by_movie(movie)


    # ======================================
    # COLLABORATIVE FILTERING
    # ======================================

    elif choice == "2":

        user_id = int(
            input("\nEnter User ID: ")
        )

        recommend_for_user(user_id)


    # ======================================
    # SVD
    # ======================================

    elif choice == "3":

        user_id = int(
            input("\nEnter User ID: ")
        )

        recommend_by_svd(user_id)


    # ======================================
    # HYBRID
    # ======================================

    elif choice == "4":

        user_id = int(
            input("\nEnter User ID: ")
        )

        movie = input(
            "\nEnter a movie you like: "
        )

        recommend_hybrid(
            user_id,
            movie
        )


    # ======================================
    # CANDIDATE GENERATION
    # ======================================

    elif choice == "5":

        user_id = int(
            input("\nEnter User ID: ")
        )

        movie = input(
            "\nEnter a movie you like: "
        )

        generate_candidates(
            user_id,
            movie
        )


    # ======================================
    # EXIT
    # ======================================

    elif choice == "6":

        print("\nGoodbye! 👋")
        break


    # ======================================
    # INVALID OPTION
    # ======================================

    else:

        print("\n❌ Invalid option!")