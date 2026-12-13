from recommender import (
    recommend_by_movie,
    recommend_for_user,
    recommend_by_svd,
    recommend_hybrid,
    generate_candidates,
    show_user_profile
)


def get_user_id():
    while True:
        try:
            user_id = int(input("\nEnter User ID: "))

            if user_id <= 0:
                print("Please enter a valid positive User ID.")
                continue

            return user_id

        except ValueError:
            print("Invalid input! Enter a numeric User ID.")


def get_movie_name():
    while True:
        movie = input("\nEnter a movie name: ").strip()

        if movie:
            return movie

        print("Movie name cannot be empty.")


def pause():
    input("\nPress Enter to return to the main menu...")


def main():

    print("=" * 45)
    print("🎬 CineMatch")
    print("Movie Recommendation System")
    print("=" * 45)

    while True:

        print("\n========== MAIN MENU ==========")
        print("1. Recommend movies by movie")
        print("2. Recommend movies for user")
        print("3. SVD recommendations")
        print("4. Hybrid recommendations")
        print("5. Generate candidates")
        print("6. View personalized user profile")
        print("7. Exit")
        print("===============================")

        choice = input("\nChoose an option (1-7): ").strip()

        try:

            if choice == "1":

                movie = get_movie_name()
                recommend_by_movie(movie)
                pause()

            elif choice == "2":

                user_id = get_user_id()
                recommend_for_user(user_id)
                pause()

            elif choice == "3":

                user_id = get_user_id()
                recommend_by_svd(user_id)
                pause()

            elif choice == "4":

                user_id = get_user_id()
                movie = get_movie_name()

                recommend_hybrid(
                    user_id,
                    movie
                )

                pause()

            elif choice == "5":

                user_id = get_user_id()
                movie = get_movie_name()

                generate_candidates(
                    user_id,
                    movie
                )

                pause()

            elif choice == "6":

                user_id = get_user_id()
                show_user_profile(user_id)
                pause()

            elif choice == "7":

                print("\nThanks for using CineMatch! 🎬")
                print("Goodbye! 👋")
                break

            else:

                print("\n❌ Invalid option! Please choose 1-7.")

        except KeyboardInterrupt:

            print("\n\nOperation cancelled.")
            pause()

        except Exception as error:

            print(f"\n❌ Something went wrong: {error}")
            pause()


if __name__ == "__main__":
    main()